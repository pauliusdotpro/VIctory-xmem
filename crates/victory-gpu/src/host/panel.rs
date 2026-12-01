//! Live translucent rounded-corner TrueType statistics HUD (`VICTORY_PANEL=1` or
//! `VICTORY_PANEL=compact`).
//!
//! Hotkeys (only while the game window has focus):
//! - `F3` (tap): hide / show.
//! - `Shift+F3`: toggle compact mode.
//! - `F3` held + arrow key: move to the corner in that direction (no wrap-around).
//! - `F3` held + `+`/`=` or `-` (main row or keypad): one size step up or down
//!   (one pixel of character width: about 7-12 %, the same on both axes).
//! - `F3` held + `0`: back to the default scale (`VICTORY_PANEL_SCALE`, else 1).
//!
//! Renders real anti-aliased monospace TrueType text (`DejaVu Sans Mono` via GDI
//! into a 32-bit memory DIB) and alpha-blends it into a corner of the swapchain
//! backbuffer with an analytical SDF rounded rectangle, hairline border, and
//! smoked-glass translucent backdrop (~76% opacity). Every text slot is
//! measured: a value that would not fit is drawn tighter instead of cut.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{COLORREF, RECT};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::*;
use windows::core::{PCSTR, PCWSTR, s, w};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_ADD, VK_DOWN, VK_F3, VK_LEFT, VK_NUMPAD0, VK_OEM_MINUS, VK_OEM_PLUS,
    VK_RIGHT, VK_SHIFT, VK_SUBTRACT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::{Host, HostList, transition};

const EVERY: Duration = Duration::from_millis(250);
const GRAPH_BARS: usize = 110;
const WINDOW_SAMPLES: usize = 240;
const HITCH_MS: f64 = 80.0;
const UPLOADS: usize = 4;

const MODE_HIDDEN: u8 = 0;
const MODE_FULL: u8 = 1;
const MODE_COMPACT: u8 = 2;

/// Layout size in units. One unit is a sixth of a regular-font character's
/// width on both axes, so the panel always scales evenly.
const FULL_SIZE: (u32, u32) = (660, 216);
const COMPACT_SIZE: (u32, u32) = (420, 66);
/// Gap to both screen edges of whichever corner the panel sits in.
const MARGIN: i32 = 12;
/// Character width in pixels, the panel's size, from smallest to largest.
const ADVANCE_MIN: i32 = 5;
const ADVANCE_MAX: i32 = 48;
/// Presents a replaced HUD's resources are kept for before release, so no
/// in-flight command list still reads them.
const RETIRE_AFTER: u32 = 64;

const CORNER_RIGHT: u8 = 1;
const CORNER_BOTTOM: u8 = 2;

const BG_R: u8 = 14;
const BG_G: u8 = 16;
const BG_B: u8 = 22;

const SHADER_SRC: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Size : register(b0) { float2 panel_size; float scale; };
Texture2D<float4> hud : register(t0);
SamplerState samp : register(s0);

struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(v.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return v;
}

float rounded_box_sdf(float2 p, float2 half_size, float radius) {
    float2 q = abs(p) - half_size + radius;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float2 px = v.uv * panel_size;
    float2 half_size = panel_size * 0.5;
    float sdf = rounded_box_sdf(px - half_size, half_size - 0.5, 8.0 * scale);
    float mask = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if (mask <= 0.001) discard;

    float3 base_bg = float3(14.0 / 255.0, 16.0 / 255.0, 22.0 / 255.0);
    float3 col = hud.SampleLevel(samp, v.uv, 0).rgb;

    float diff = max(abs(col.r - base_bg.r), max(abs(col.g - base_bg.g), abs(col.b - base_bg.b)));
    float fg = saturate(diff * 8.0);
    float alpha = lerp(0.76, 0.98, fg) * mask;

    float edge = sdf / scale;
    float border = smoothstep(-1.6, -0.6, edge) * (1.0 - smoothstep(-0.4, 0.6, edge));
    col = lerp(col, float3(0.42, 0.46, 0.56), border * 0.55);
    alpha = max(alpha, border * 0.55 * mask);

    return float4(col, alpha);
}
"#;

fn initial_mode() -> u8 {
    match std::env::var("VICTORY_PANEL")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("compact") | Some("2") => MODE_COMPACT,
        Some("0") | Some("off") | Some("false") => MODE_HIDDEN,
        _ => MODE_FULL,
    }
}

fn asked_scale() -> f64 {
    static ASKED: OnceLock<f64> = OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("VICTORY_PANEL_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && (0.25..=4.0).contains(v))
            .unwrap_or(1.0)
    })
}

/// The resolution-only panel scale in thirds, as before the scale hotkeys:
/// `VICTORY_PANEL_SCALE` included, never below 1.
fn base_thirds(height: u32) -> i32 {
    ((f64::from(height) / 900.0 * asked_scale() * 3.0).round() as i32).clamp(3, 18)
}

/// Default character width in pixels for this output height: six units at
/// the resolution scale (10 px at 1440p).
fn base_advance(height: u32) -> i32 {
    base_thirds(height) * 2
}

/// Character width in pixels the panel is drawn at: the default plus the
/// `F3` +/- steps, one pixel each.
fn advance_for(height: u32) -> i32 {
    let base = base_advance(height);
    BASE_ADVANCE.store(base, Ordering::Relaxed);
    (base + SCALE_STEPS.load(Ordering::Relaxed)).clamp(ADVANCE_MIN, ADVANCE_MAX)
}

fn mode_cell() -> &'static AtomicU8 {
    static MODE: OnceLock<AtomicU8> = OnceLock::new();
    MODE.get_or_init(|| AtomicU8::new(initial_mode()))
}

fn last_visible_cell() -> &'static AtomicU8 {
    static LAST: OnceLock<AtomicU8> = OnceLock::new();
    LAST.get_or_init(|| {
        let init = initial_mode();
        AtomicU8::new(if init == MODE_COMPACT {
            MODE_COMPACT
        } else {
            MODE_FULL
        })
    })
}

/// `CORNER_RIGHT | CORNER_BOTTOM` bits; 0 is top-left.
static CORNER: AtomicU8 = AtomicU8::new(0);

/// `F3` +/- steps from the default size, one pixel of character width each.
static SCALE_STEPS: AtomicI32 = AtomicI32::new(0);
/// The last default character width, to keep the steps within range.
static BASE_ADVANCE: AtomicI32 = AtomicI32::new(10);

#[derive(Clone, Copy)]
enum Chord {
    Left,
    Right,
    Up,
    Down,
    Grow,
    Shrink,
    Reset,
}

/// Keys that act while `F3` is held. `+` shares a key with `=` on US-style
/// layouts (`VK_OEM_PLUS` either way); the keypad keys work too.
const CHORDS: [(u16, Chord); 10] = [
    (VK_LEFT, Chord::Left),
    (VK_RIGHT, Chord::Right),
    (VK_UP, Chord::Up),
    (VK_DOWN, Chord::Down),
    (VK_OEM_PLUS, Chord::Grow),
    (VK_ADD, Chord::Grow),
    (VK_OEM_MINUS, Chord::Shrink),
    (VK_SUBTRACT, Chord::Shrink),
    (b'0' as u16, Chord::Reset),
    (VK_NUMPAD0, Chord::Reset),
];

fn key_down(vk: u16) -> bool {
    // SAFETY: plain Windows key-state query.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

fn foreground_is_ours() -> bool {
    let mut process = 0;
    // SAFETY: plain foreground-window query.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

fn show() {
    if mode_cell().load(Ordering::Relaxed) == MODE_HIDDEN {
        let restore = last_visible_cell().load(Ordering::Relaxed);
        mode_cell().store(restore, Ordering::Relaxed);
    }
}

fn apply(chord: Chord) {
    let corner = CORNER.load(Ordering::Relaxed);
    let steps = SCALE_STEPS.load(Ordering::Relaxed);
    let base = BASE_ADVANCE.load(Ordering::Relaxed);
    let step = |d: i32| {
        let next = (steps + d).clamp(ADVANCE_MIN - base, ADVANCE_MAX - base);
        SCALE_STEPS.store(next, Ordering::Relaxed);
    };
    match chord {
        Chord::Left => CORNER.store(corner & !CORNER_RIGHT, Ordering::Relaxed),
        Chord::Right => CORNER.store(corner | CORNER_RIGHT, Ordering::Relaxed),
        Chord::Up => CORNER.store(corner & !CORNER_BOTTOM, Ordering::Relaxed),
        Chord::Down => CORNER.store(corner | CORNER_BOTTOM, Ordering::Relaxed),
        Chord::Grow => step(1),
        Chord::Shrink => step(-1),
        Chord::Reset => SCALE_STEPS.store(0, Ordering::Relaxed),
    }
}

/// `F3` state between frames. A plain `F3` tap hides / shows on release, so
/// that holding it for a chord does not also toggle the panel.
#[derive(Default)]
struct Hotkeys {
    f3: bool,
    chorded: bool,
    held: u16,
}

impl Hotkeys {
    fn poll(&mut self) {
        if !foreground_is_ours() {
            *self = Hotkeys::default();
            return;
        }
        let f3 = key_down(VK_F3);
        let mut held = 0u16;
        for (i, &(vk, _)) in CHORDS.iter().enumerate() {
            if key_down(vk) {
                held |= 1 << i;
            }
        }
        let pressed = held & !self.held;
        self.held = held;

        if f3 && !self.f3 {
            self.chorded = false;
            if key_down(VK_SHIFT) {
                let next = if mode_cell().load(Ordering::Relaxed) == MODE_COMPACT {
                    MODE_FULL
                } else {
                    MODE_COMPACT
                };
                mode_cell().store(next, Ordering::Relaxed);
                last_visible_cell().store(next, Ordering::Relaxed);
                self.chorded = true;
            }
        }
        if f3 && pressed != 0 {
            for (i, &(_, chord)) in CHORDS.iter().enumerate() {
                if pressed & (1 << i) != 0 {
                    apply(chord);
                }
            }
            show();
            self.chorded = true;
        }
        if !f3 && self.f3 && !self.chorded {
            let cur = mode_cell().load(Ordering::Relaxed);
            if cur == MODE_HIDDEN {
                show();
            } else {
                last_visible_cell().store(cur, Ordering::Relaxed);
                mode_cell().store(MODE_HIDDEN, Ordering::Relaxed);
            }
        }
        self.f3 = f3;
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

const COL_BG: COLORREF = rgb(BG_R, BG_G, BG_B);
const COL_TRACK: COLORREF = rgb(24, 27, 36);
const COL_RULE: COLORREF = rgb(62, 68, 84);
const COL_DIM: COLORREF = rgb(146, 154, 168);
const COL_TEXT: COLORREF = rgb(236, 240, 246);
const COL_GREEN: COLORREF = rgb(92, 222, 130);
const COL_AMBER: COLORREF = rgb(240, 190, 78);
const COL_RED: COLORREF = rgb(236, 86, 86);
const COL_CYAN: COLORREF = rgb(104, 206, 244);

fn fps_col(fps: f64) -> COLORREF {
    if fps >= 29.0 {
        COL_GREEN
    } else if fps >= 20.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn ms_col(ms: f64) -> COLORREF {
    if ms <= 34.5 {
        COL_GREEN
    } else if ms <= 52.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn pct_col(pct: f64, warn: f64, crit: f64) -> COLORREF {
    if pct >= crit {
        COL_RED
    } else if pct >= warn {
        COL_AMBER
    } else {
        COL_GREEN
    }
}

#[derive(Default)]
struct CpuClock {
    last_wall: Option<Instant>,
    last_proc: u64,
    last_sys_busy: u64,
    last_sys_total: u64,
    proc_pct: f64,
    proc_cores: f64,
    sys_pct: f64,
}

fn ft_u64(ft: FILETIME) -> u64 {
    u64::from(ft.dwLowDateTime) | (u64::from(ft.dwHighDateTime) << 32)
}

impl CpuClock {
    fn sample(&mut self, now: Instant) {
        let (mut c, mut e, mut k, mut u) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        let (mut si, mut sk, mut su) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // SAFETY: plain Windows timing queries on our own process.
        let ok_p =
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0;
        let ok_s = unsafe { GetSystemTimes(&mut si, &mut sk, &mut su) } != 0;
        let proc_ticks = if ok_p {
            ft_u64(k).saturating_add(ft_u64(u))
        } else {
            0
        };
        let sys_total = if ok_s {
            ft_u64(sk).saturating_add(ft_u64(su))
        } else {
            0
        };
        let sys_busy = if ok_s {
            sys_total.saturating_sub(ft_u64(si))
        } else {
            0
        };
        if let Some(prev) = self.last_wall {
            let wall_ticks = now.duration_since(prev).as_secs_f64() * 1e7;
            if wall_ticks > 1.0 {
                let dp = proc_ticks.saturating_sub(self.last_proc) as f64;
                let cpus = std::thread::available_parallelism().map_or(16, usize::from) as f64;
                self.proc_cores = (dp / wall_ticks).clamp(0.0, cpus);
                self.proc_pct = (self.proc_cores / cpus * 100.0).clamp(0.0, 100.0);
                let dt = sys_total.saturating_sub(self.last_sys_total) as f64;
                let db = sys_busy.saturating_sub(self.last_sys_busy) as f64;
                if dt > 1.0 {
                    self.sys_pct = (db / dt * 100.0).clamp(0.0, 100.0);
                }
            }
        }
        self.last_wall = Some(now);
        self.last_proc = proc_ticks;
        self.last_sys_busy = sys_busy;
        self.last_sys_total = sys_total;
    }
}

fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

fn system_ram() -> (u64, u64, u64, u32) {
    // SAFETY: plain Windows system memory query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.dwMemoryLoad,
    )
}

fn gpu_name(host: &Host) -> String {
    let Some(adapter) = host.adapter.as_ref() else {
        return "Host D3D12 GPU".to_owned();
    };
    // SAFETY: plain DXGI descriptor query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return "Host D3D12 GPU".to_owned();
    };
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end])
        .trim()
        .to_owned();
    if name.is_empty() {
        "Host D3D12 GPU".to_owned()
    } else {
        name
    }
}

/// The CPU's brand string (CPUID leaves `0x8000_0002..=4`), without the
/// trademark marks, ` Processor` and Intel's ` CPU @ <clock>` tail.
fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            #[allow(unused_unsafe)]
            // SAFETY: CPUID exists on every x86-64 CPU.
            let max = unsafe { __cpuid(0x8000_0000) }.eax;
            if max >= 0x8000_0004 {
                let mut bytes = Vec::with_capacity(48);
                for leaf in 0x8000_0002u32..=0x8000_0004 {
                    #[allow(unused_unsafe)]
                    // SAFETY: leaf checked against the highest extended leaf.
                    let r = unsafe { __cpuid(leaf) };
                    for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                        bytes.extend_from_slice(&reg.to_le_bytes());
                    }
                }
                let raw = String::from_utf8_lossy(&bytes).replace('\0', " ");
                let mut name = raw
                    .replace("(R)", "")
                    .replace("(TM)", "")
                    .replace("(tm)", "");
                if let Some(at) = name.find(" CPU @") {
                    name.truncate(at);
                }
                let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
                let name = name.strip_suffix(" Processor").unwrap_or(&name).to_owned();
                if !name.is_empty() {
                    return name;
                }
            }
        }
        "Unknown CPU".to_owned()
    })
}

/// `AMD Ryzen 7 9800X3D 8-Core` -> `AMD Ryzen 7 9800X3D` (compact line).
fn short_cpu(name: &str) -> &str {
    match name.rsplit_once(' ') {
        Some((head, last)) if last.ends_with("-Core") => head,
        _ => name,
    }
}

/// `AMD Radeon RX 9070 XT (RADV GFX1201)` -> `RX 9070 XT (RADV GFX1201)`.
fn short_gpu(name: &str) -> &str {
    [
        "AMD Radeon ",
        "NVIDIA GeForce ",
        "Intel Arc ",
        "Intel(R) Arc(TM) ",
    ]
    .iter()
    .find_map(|p| name.strip_prefix(p))
    .unwrap_or(name)
}

/// A counter that stays within six characters: `21914`, `148k`, `12.8M`.
fn count(n: u64) -> String {
    if n < 100_000 {
        n.to_string()
    } else if n < 10_000_000 {
        format!("{}k", (n + 500) / 1000)
    } else {
        format!("{:.1}M", n as f64 / 1e6)
    }
}

/// What renders the title's frame below the output size, and at what scale.
struct Upscaler {
    scale: f32,
    name: &'static str,
    short: &'static str,
}

impl Upscaler {
    /// The title's render size for `output`, as it computes it (truncated).
    fn render_size(&self, output: [u32; 2]) -> [u32; 2] {
        output.map(|v| (v as f32 * self.scale) as u32)
    }
}

/// From the switches the loader applies: `VICTORY_FSR_4K` (FSR 4 to 4K at its
/// preset's scale), else the title's own upscaler at `VICTORY_RENDER_SCALE`
/// (0.5 to 1.0; 2/3 without it, the title's Series X default).
fn upscaler() -> &'static Upscaler {
    static IT: OnceLock<Upscaler> = OnceLock::new();
    IT.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase());
        let fsr = |scale, name, short| Upscaler { scale, name, short };
        match var("VICTORY_FSR_4K").as_deref() {
            Some("quality") => fsr(2.0 / 3.0, "FSR 4 Quality", "FSR4 Q"),
            Some("balanced") => fsr(1.0 / 1.7, "FSR 4 Balanced", "FSR4 B"),
            Some("performance") => fsr(0.5, "FSR 4 Performance", "FSR4 P"),
            _ => Upscaler {
                scale: var("VICTORY_RENDER_SCALE")
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|s| (0.5..=1.0).contains(s))
                    .unwrap_or(2.0 / 3.0),
                name: "Built in",
                short: "Built in",
            },
        }
    })
}

#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),                    // 0: submit thread busy us
            get(&CARD_CLOCK_US[0]),             // 1: GPU idle us
            get(&CARD_CLOCK_US[1]),             // 2: GPU idle behind us us
            get(&CARD_CLOCK_US[2]),             // 3: CPU wait on GPU us
            get(&PREPARING[0]),                 // 4: copy prep us
            get(&PREPARING[1]),                 // 5: copy prep bytes
            get(&PREPARING[2]),                 // 6: tex upload us
            get(&PREPARING[3]),                 // 7: tex upload bytes
            get(&crate::shadow::CARD_STATS[0]), // 8: buffer upload bytes
            crate::draw::drawn(),               // 9: draw calls
            record_ns,                          // 10: record ns (diag)
        ])
    }

    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

struct Snapshot {
    fps: f64,
    ms: f64,
    low_1pct_fps: f64,
    worst_ms: f64,
    hitches_10s: usize,
    last_hitch: Option<(f64, u64)>,
    output_size: [u32; 2],
    render_size: [u32; 2],
    upscaler: &'static Upscaler,
    mode_tag: String,
    proc_cpu_pct: f64,
    proc_cores: f64,
    sys_cpu_pct: f64,
    c: [f64; COUNTERS],
    dropped: u64,
    overlay_us: f64,
    adapter: String,
    cpu: &'static str,
    vram_used: u64,
    vram_budget: u64,
    shared_used: u64,
    vram_rt: u64,
    vram_tex: u64,
    vram_buf: u64,
    vram_bvh: u64,
    tex_alive_n: u64,
    tex_q_due: u64,
    tex_q_wait: u64,
    tex_staging: u64,
    host_lists_alive: u64,
    um_ram: u64,
    um_vram: u64,
    um_inplace: u64,
    um_refused: u64,
    private_bytes: u64,
    working_bytes: u64,
    sys_total: u64,
    sys_avail: u64,
    commit_left: u64,
    mem_load_pct: u32,
    bars_ms: Vec<f32>,
}

struct GdiSurface {
    w: u32,
    h: u32,
    wide: i32,
    /// Width in pixels of ten regular-font characters; a unit is a sixth of
    /// a character on both axes.
    ten_chars: i32,
    dc: HDC,
    bmp: HBITMAP,
    old_bmp: HGDIOBJ,
    font_head: HFONT,
    font_bold: HFONT,
    font_reg: HFONT,
    bits: *const u8,
}

// SAFETY: owned exclusively by `Panel` under the presenter mutex.
unsafe impl Send for GdiSurface {}

impl Drop for GdiSurface {
    fn drop(&mut self) {
        // SAFETY: resources created by `GdiSurface::new`.
        unsafe {
            let _ = SelectObject(self.dc, self.old_bmp);
            let _ = DeleteObject(self.font_head.into());
            let _ = DeleteObject(self.font_bold.into());
            let _ = DeleteObject(self.font_reg.into());
            let _ = DeleteObject(self.bmp.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

fn make_font(height: i32, weight: i32, face: PCWSTR) -> HFONT {
    // SAFETY: plain GDI TrueType font creation.
    unsafe {
        CreateFontW(
            -height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_TT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            (FIXED_PITCH.0 | FF_MODERN.0) as u32,
            face,
        )
    }
}

fn text_width(dc: HDC, font: HFONT, s: &[u16]) -> i32 {
    let mut size = windows::Win32::Foundation::SIZE::default();
    // SAFETY: valid memory DC and font.
    unsafe {
        let _ = SelectObject(dc, font.into());
        let _ = GetTextExtentPoint32W(dc, s, &mut size);
    }
    size.cx
}

/// A regular font whose characters are `advance` pixels wide (DejaVu Sans
/// Mono's are 0.602 em, rounded by GDI), its em height and the width of ten
/// characters. Falls back to the nearest it found for another face.
fn font_for_advance(dc: HDC, face: PCWSTR, advance: i32) -> (HFONT, i32, i32) {
    let ten: Vec<u16> = "0000000000".encode_utf16().collect();
    let mut height = (advance * 1000 + 301) / 602;
    let mut tried: Option<(HFONT, i32, i32)> = None;
    for _ in 0..4 {
        let font = make_font(height, FW_NORMAL.0 as i32, face);
        let ten_chars = text_width(dc, font, &ten).max(10);
        let got = (ten_chars + 5) / 10;
        let better = tried
            .as_ref()
            .is_none_or(|t| (got - advance).abs() < ((t.2 + 5) / 10 - advance).abs());
        if better {
            if let Some((old, _, _)) = tried.replace((font, height, ten_chars)) {
                // SAFETY: a font this function made and no DC holds selected.
                unsafe {
                    let _ = DeleteObject(old.into());
                }
            }
        } else {
            // SAFETY: as above.
            unsafe {
                let _ = DeleteObject(font.into());
            }
        }
        if got == advance {
            break;
        }
        height += if got < advance { 1 } else { -1 };
    }
    tried.expect("one font was made")
}

/// Head box width in units: fits "999.9 FPS  9999.9 ms" in the head font.
const HEAD_W: i32 = 156;
const BADGE_X: i32 = 171;

impl GdiSurface {
    fn new(wide: u32, tall: u32, advance: i32) -> Option<Self> {
        // SAFETY: self-contained GDI memory DC + top-down 32-bit BGRA DIB section.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let face = w!("DejaVu Sans Mono");
            let (font_reg, em, ten_chars) = font_for_advance(dc, face, advance);
            let font_bold = make_font(em, FW_BOLD.0 as i32, face);
            let font_head = make_font((em * 6 + 2) / 5, FW_BOLD.0 as i32, face);
            let unit = |v: u32| ((v as i32 * ten_chars * 2 + 60).div_euclid(120)) as u32;
            let (w, h) = (unit(wide), unit(tall));
            let free = || {
                let _ = DeleteObject(font_head.into());
                let _ = DeleteObject(font_bold.into());
                let _ = DeleteObject(font_reg.into());
                let _ = DeleteDC(dc);
            };
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let Ok(bmp) = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            else {
                free();
                return None;
            };
            if bits.is_null() {
                let _ = DeleteObject(bmp.into());
                free();
                return None;
            }
            let old_bmp = SelectObject(dc, bmp.into());
            let _ = SetBkMode(dc, TRANSPARENT);
            Some(Self {
                w,
                h,
                wide: wide as i32,
                ten_chars,
                dc,
                bmp,
                old_bmp,
                font_head,
                font_bold,
                font_reg,
                bits: bits.cast(),
            })
        }
    }

    /// Units (six per regular character, on both axes) to pixels.
    fn px(&self, v: i32) -> i32 {
        (v * self.ten_chars * 2 + 60).div_euclid(120)
    }

    fn fill_px(&self, r: RECT, col: COLORREF) {
        // SAFETY: valid memory DC owned by `self`.
        unsafe {
            let brush = CreateSolidBrush(col);
            FillRect(self.dc, &r, brush);
            let _ = DeleteObject(brush.into());
        }
    }

    fn fill_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32, col: COLORREF) {
        self.fill_px(
            RECT {
                left: self.px(x0),
                top: self.px(y0),
                right: self.px(x1),
                bottom: self.px(y1),
            },
            col,
        );
    }

    /// Draw `s` in a slot `max_w` units wide; returns the drawn width in
    /// units. Text that is too long is first drawn with tighter character
    /// spacing (up to a third of a character each), and cut with "..." only
    /// past that.
    fn text(&self, font: HFONT, x: i32, y: i32, max_w: i32, s: &str, col: COLORREF) -> i32 {
        let mut wide: Vec<u16> = s.encode_utf16().collect();
        if wide.is_empty() {
            return 0;
        }
        let left = self.px(x);
        let avail = self.px(x + max_w) - left;
        let need = text_width(self.dc, font, &wide);
        let n = wide.len() as i32;
        let squeeze = if need > avail {
            ((need - avail + n - 1) / n).min((self.ten_chars / 30).max(1))
        } else {
            0
        };
        // SAFETY: valid memory DC and font owned by `self`.
        unsafe {
            let _ = SelectObject(self.dc, font.into());
            let _ = SetTextColor(self.dc, col);
            SetTextCharacterExtra(self.dc, -squeeze);
            let mut r = RECT {
                left,
                top: self.px(y),
                right: left + avail,
                bottom: self.px(y + 20),
            };
            DrawTextW(
                self.dc,
                &mut wide,
                &mut r,
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
            );
            SetTextCharacterExtra(self.dc, 0);
        }
        let drawn = (need - squeeze * n).min(avail);
        (drawn * 60 + self.ten_chars - 1) / self.ten_chars
    }

    fn section(&self, x: i32, y: i32, col_w: i32, title: &str) {
        let mid_y = y + 5;
        self.fill_rect(x, mid_y, x + 6, mid_y + 1, COL_RULE);
        let used = self.text(self.font_bold, x + 9, y, col_w - 11, title, COL_TEXT);
        let after = x + 9 + used + 4;
        if after < x + col_w - 3 {
            self.fill_rect(after, mid_y, x + col_w - 3, mid_y + 1, COL_RULE);
        }
    }

    /// Label (12 characters) and value (the rest of the column, 22
    /// characters at the full panel's 210-unit columns).
    fn kv(&self, x: i32, y: i32, col_w: i32, label: &str, val: &str, col: COLORREF) {
        let val_x = x + 75;
        self.text(self.font_reg, x + 3, y, 70, label, COL_DIM);
        self.text(
            self.font_reg,
            val_x,
            y,
            (x + col_w - val_x - 2).max(20),
            val,
            col,
        );
    }

    fn graph(&self, s: &Snapshot, gx: i32, gy: i32, bars_max: usize, gh: i32) -> i32 {
        let gw = (bars_max as i32) * 3;
        self.fill_rect(gx, gy, gx + gw, gy + gh, COL_TRACK);
        self.fill_rect(gx, gy + gh / 2, gx + gw, gy + gh / 2 + 1, COL_RULE);
        let skip = s.bars_ms.len().saturating_sub(bars_max);
        let slice = &s.bars_ms[skip..];
        let start = bars_max.saturating_sub(slice.len());
        for (i, &ft) in slice.iter().enumerate() {
            let bx = gx + ((start + i) as i32) * 3;
            let frac = (f64::from(ft) / 66.67).clamp(0.06, 1.0);
            let bh = ((frac * gh as f64).round() as i32).clamp(1, gh);
            let col = if ft <= 34.0 {
                COL_GREEN
            } else if ft <= 50.0 {
                COL_AMBER
            } else {
                COL_RED
            };
            self.fill_rect(bx, gy + gh - bh, bx + 2, gy + gh, col);
        }
        gw
    }

    fn paint(&self, s: &Snapshot, mode: u8) {
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
        let compact = mode == MODE_COMPACT;
        self.fill_px(
            RECT {
                left: 0,
                top: 0,
                right: self.w as i32,
                bottom: self.h as i32,
            },
            COL_BG,
        );

        let head = format!("{:5.1} FPS  {:5.1} ms", s.fps, s.ms);
        self.text(self.font_head, 9, 6, HEAD_W, &head, fps_col(s.fps));
        // The size the title renders at, the output size, and what scales it;
        // just the size when it renders at the output size.
        let sizes = |upscaler: &str| {
            let [ow, oh] = s.output_size;
            let [rw, rh] = s.render_size;
            if s.render_size == s.output_size {
                format!("{ow}x{oh} [Native]")
            } else {
                format!("{rw}x{rh} -> {ow}x{oh} [{upscaler}]")
            }
        };
        // Claude Opus 5.5, CGBJ-066: frame generation's state (was always "FG:OFF"):
        // on, with the frames presented a second (real and generated).
        // FG:OFF too while it is switched off (paused after a stall, or for good).
        let fg = match crate::framegen::shown_fps() {
            _ if !crate::framegen::running() => "FG:OFF".to_string(),
            Some(shown) => format!("FG:ON {shown:.0}"),
            None => "FG:ON".to_string(),
        };
        let badge = if compact {
            format!("{} | {fg}", sizes(s.upscaler.short))
        } else {
            format!(
                "VIctory {} | {} | {} | {fg}",
                env!("VICTORY_BUILD"),
                s.mode_tag,
                sizes(s.upscaler.name)
            )
        };
        self.text(
            self.font_bold,
            BADGE_X,
            7,
            self.wide - BADGE_X - 9,
            &badge,
            COL_CYAN,
        );

        let vram_pct = if s.vram_budget > 0 {
            s.vram_used as f64 * 100.0 / s.vram_budget as f64
        } else {
            0.0
        };
        let gpu_idle = (s.c[1] / 1e3).min(s.ms);
        let gpu_busy = (s.ms - gpu_idle).max(0.0);
        let hitch_col = if s.hitches_10s == 0 {
            COL_GREEN
        } else {
            COL_RED
        };

        if compact {
            let gw = self.graph(s, 9, 21, 100, 14);
            let rx = 9 + gw + 6;
            self.text(
                self.font_reg,
                rx,
                22,
                self.wide - rx - 9,
                &format!("{} hitch", s.hitches_10s),
                hitch_col,
            );
            let strip = format!(
                "1% {:.1} | S {:.0} G {:.0}ms | V {:.1}/{:.1}G {:.0}% | R {:.1}G",
                s.low_1pct_fps,
                s.c[0] / 1e3,
                gpu_busy,
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct,
                gb(s.working_bytes)
            );
            self.text(self.font_reg, 9, 38, self.wide - 18, &strip, COL_TEXT);
            let hw = format!("{} · {}", short_cpu(s.cpu), short_gpu(&s.adapter));
            self.text(self.font_reg, 9, 51, self.wide - 18, &hw, COL_DIM);
            return;
        }

        // ── Hardware line: CPU, GPU, RAM ──
        let mut x = 9;
        for (label, value) in [
            ("CPU", s.cpu.to_owned()),
            ("GPU", s.adapter.clone()),
            ("RAM", format!("{:.1} GB", gb(s.sys_total))),
        ] {
            let room = self.wide - 9 - x;
            if room < 30 {
                break;
            }
            self.text(self.font_reg, x, 21, 24, label, COL_DIM);
            x += 24;
            let used = self.text(self.font_reg, x, 21, room - 24, &value, COL_TEXT);
            x += used + 18;
        }

        let gx = 9;
        let gw = self.graph(s, gx, 35, 96, 14);
        let right_x = gx + gw + 10;
        let hitch_s = match s.last_hitch {
            Some((hms, ago)) => format!(
                "1% {:4.1}  Hitches: {} ({:.0}ms, {}s ago)",
                s.low_1pct_fps, s.hitches_10s, hms, ago
            ),
            None => format!(
                "1% {:4.1}  Hitches: 0  Max: {:.0}ms",
                s.low_1pct_fps, s.worst_ms
            ),
        };
        self.text(
            self.font_reg,
            right_x,
            36,
            self.wide - right_x - 9,
            &hitch_s,
            hitch_col,
        );

        let top_y = 55;
        let row_h = 12;
        let col_w = 210;
        let c1 = 9;
        let c2 = c1 + col_w + 6;
        let c3 = c2 + col_w + 6;
        let r = |row: i32| top_y + row * row_h;

        // ── Column 1: Frames & CPU ──
        self.section(c1, r(0), col_w, "Frames");
        self.kv(
            c1,
            r(1),
            col_w,
            "1% low",
            &format!("{:.1} FPS", s.low_1pct_fps),
            fps_col(s.low_1pct_fps),
        );
        self.kv(
            c1,
            r(2),
            col_w,
            "Worst",
            &format!("{:.1} ms", s.worst_ms),
            ms_col(s.worst_ms),
        );
        self.kv(
            c1,
            r(3),
            col_w,
            "Output",
            &format!("{}x{}", s.output_size[0], s.output_size[1]),
            COL_TEXT,
        );
        self.kv(
            c1,
            r(4),
            col_w,
            "Dropped",
            &format!("{} draws", count(s.dropped)),
            if s.dropped == 0 { COL_GREEN } else { COL_AMBER },
        );

        self.section(c1, r(6), col_w, "CPU");
        self.kv(
            c1,
            r(7),
            col_w,
            "VIctory",
            &format!("{:.0}% ({:.1} cores)", s.proc_cpu_pct, s.proc_cores),
            pct_col(s.proc_cpu_pct, 65.0, 85.0),
        );
        self.kv(
            c1,
            r(8),
            col_w,
            "Machine",
            &format!("{:.0}%", s.sys_cpu_pct),
            pct_col(s.sys_cpu_pct, 75.0, 92.0),
        );
        self.kv(
            c1,
            r(9),
            col_w,
            "Submit",
            &format!("{:.1} ms/f", s.c[0] / 1e3),
            ms_col(s.c[0] / 1e3),
        );
        self.kv(
            c1,
            r(10),
            col_w,
            "Copy prep",
            &format!("{:.1} ms/f", s.c[4] / 1e3),
            ms_col(s.c[4] / 1e3 * 1.4),
        );
        self.kv(
            c1,
            r(11),
            col_w,
            "xmem pool",
            &format!("V {:.1} GB  R {:.1} GB", gb(s.um_vram), gb(s.um_ram)),
            COL_GREEN,
        );
        self.text(
            self.font_reg,
            c1 + 3,
            r(12) + 1,
            col_w,
            "F3 hide  Shift+F3 compact",
            COL_DIM,
        );
        self.text(
            self.font_reg,
            c3 + 3,
            r(12) + 1,
            col_w,
            "F3+Arrows move  F3+ +/-/0 size",
            COL_DIM,
        );

        // ── Column 2: GPU & VRAM ──
        self.section(c2, r(0), col_w, "GPU");
        self.kv(
            c2,
            r(1),
            col_w,
            "Draws",
            &format!("{}/f", count(s.c[9] as u64)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(2),
            col_w,
            "GPU / Wait",
            &format!("{:.1} / {:.1} ms", gpu_busy, s.c[3] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(3),
            col_w,
            "Prep / Tex",
            &format!("{:.1} / {:.1} ms", s.c[4] / 1e3, s.c[6] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(4),
            col_w,
            "Transfers",
            &format!("{:.1} MB/f up", mb(s.c[8] as u64 + s.c[7] as u64)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(5),
            col_w,
            "xmem maps",
            &format!(
                "{} direct / {} ref",
                count(s.um_inplace),
                count(s.um_refused)
            ),
            if s.um_refused == 0 {
                COL_GREEN
            } else {
                COL_AMBER
            },
        );

        self.section(c2, r(7), col_w, "GPU Memory");
        self.kv(
            c2,
            r(8),
            col_w,
            "VRAM",
            &format!(
                "{:.2}/{:.2} GB ({:.0}%)",
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct
            ),
            pct_col(vram_pct, 82.0, 91.0),
        );
        self.kv(
            c2,
            r(9),
            col_w,
            "Shared GPU",
            &format!("{:.2} GB", gb(s.shared_used)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(10),
            col_w,
            "RT / Tex",
            &format!("{:.2} / {:.2} GB", gb(s.vram_rt), gb(s.vram_tex)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(11),
            col_w,
            "Buf / BVH",
            &format!("{:.2} / {:.2} GB", gb(s.vram_buf), gb(s.vram_bvh)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(12),
            col_w,
            "Tex queue",
            &format!("{} due / {} wait", count(s.tex_q_due), count(s.tex_q_wait)),
            if s.tex_q_due > 400 {
                COL_AMBER
            } else {
                COL_GREEN
            },
        );

        // ── Column 3: Translation & System Memory ──
        self.section(c3, r(0), col_w, "Translation");
        self.kv(
            c3,
            r(1),
            col_w,
            "Tex alive",
            &format!("{} handles", count(s.tex_alive_n)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(2),
            col_w,
            "Tex staging",
            &format!("{:.0} MB", mb(s.tex_staging)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(3),
            col_w,
            "Host lists",
            &format!("{} alive", count(s.host_lists_alive)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(4),
            col_w,
            "HUD cost",
            &format!("{:.0} us/f", s.overlay_us),
            COL_DIM,
        );

        self.section(c3, r(6), col_w, "Process & System");
        self.kv(
            c3,
            r(7),
            col_w,
            "Private",
            &format!("{:.2} GB", gb(s.private_bytes)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(8),
            col_w,
            "Working set",
            &format!("{:.2} GB", gb(s.working_bytes)),
            COL_TEXT,
        );

        let sys_used = s.sys_total.saturating_sub(s.sys_avail);
        let sys_pct = if s.sys_total > 0 {
            sys_used as f64 * 100.0 / s.sys_total as f64
        } else {
            0.0
        };
        let (pressure, pcol) = if s.mem_load_pct >= 92 || gb(s.sys_avail) < 2.0 {
            ("Critical", COL_RED)
        } else if s.mem_load_pct >= 82 || gb(s.sys_avail) < 4.5 {
            ("Elevated", COL_AMBER)
        } else {
            ("Normal", COL_GREEN)
        };
        self.kv(
            c3,
            r(9),
            col_w,
            "System RAM",
            &format!(
                "{:.1}/{:.1} GB ({:.0}%)",
                gb(sys_used),
                gb(s.sys_total),
                sys_pct
            ),
            pct_col(sys_pct, 80.0, 90.0),
        );
        self.kv(
            c3,
            r(10),
            col_w,
            "Available",
            &format!("{:.2} GB ({pressure})", gb(s.sys_avail)),
            pcol,
        );
        self.kv(
            c3,
            r(11),
            col_w,
            "Commit left",
            &format!("{:.1} GB", gb(s.commit_left)),
            COL_DIM,
        );
    }

    fn copy_to_upload(&self, dst: *mut u8, pitch: usize) {
        let row_bytes = (self.w as usize) * 4;
        // SAFETY: `self.bits` is a top-down `w * h * 4` BGRA DIB and `dst` is `pitch * h`.
        unsafe {
            for y in 0..self.h as usize {
                std::ptr::copy_nonoverlapping(
                    self.bits.add(y * row_bytes),
                    dst.add(y * pitch),
                    row_bytes,
                );
            }
        }
    }
}

fn compile_shader(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source and entry names.
    unsafe {
        D3DCompile(
            SHADER_SRC.as_ptr().cast(),
            SHADER_SRC.len(),
            s!("victory-hud"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            None,
        )?;
    }
    code.ok_or_else(windows::core::Error::empty)
}

struct GpuHud {
    format: DXGI_FORMAT,
    mode: u8,
    advance: i32,
    w: u32,
    h: u32,
    pitch: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    texture: ID3D12Resource,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    gdi: GdiSurface,
    turn: usize,
    fresh: bool,
    initialized: bool,
}

// SAFETY: free-threaded D3D12 resources + GdiSurface accessed only under presenter lock.
unsafe impl Send for GpuHud {}

impl GpuHud {
    fn new(host: &Host, format: DXGI_FORMAT, mode: u8, advance: i32) -> Option<Self> {
        let (wide, tall) = if mode == MODE_COMPACT {
            COMPACT_SIZE
        } else {
            FULL_SIZE
        };
        let gdi = GdiSurface::new(wide, tall, advance)?;
        let (w, h) = (gdi.w, gdi.h);
        let vs = compile_shader(s!("vs"), s!("vs_5_1")).ok()?;
        let ps = compile_shader(s!("ps"), s!("ps_5_1")).ok()?;
        let pitch = (w * 4).next_multiple_of(256);
        let upload_bytes = u64::from(pitch) * u64::from(h);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(upload_bytes))
            .collect::<Option<Vec<_>>>()?;
        // SAFETY: plain D3D12 pipeline, texture, and SRV heap creation.
        unsafe {
            let device = &host.device;
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs)).ok()?;
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.GetBufferPointer(),
                BytecodeLength: b.GetBufferSize(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND_SRC_ALPHA,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let pso = device.CreateGraphicsPipelineState(&desc).ok()?;

            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let mut texture: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .ok()?;
            let texture = texture?;

            let srv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            device.CreateShaderResourceView(
                &texture,
                None,
                srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );

            Some(Self {
                format,
                mode,
                advance,
                w,
                h,
                pitch,
                root,
                pso,
                srv_heap,
                texture,
                uploads,
                gdi,
                turn: 0,
                fresh: false,
                initialized: false,
            })
        }
    }

    fn update(&mut self, snapshot: &Snapshot) {
        self.gdi.paint(snapshot, self.mode);
        self.turn = (self.turn + 1) % UPLOADS;
        self.gdi
            .copy_to_upload(self.uploads[self.turn].1, self.pitch as usize);
        self.fresh = true;
    }
}

pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    cost: Duration,
    before: Counters,
    cpu: CpuClock,
    frame_times_ms: VecDeque<f32>,
    hitches: VecDeque<Instant>,
    last_hitch: Option<(f64, Instant)>,
    adapter: Option<String>,
    output_size: [u32; 2],
    snapshot: Option<Snapshot>,
    changed: bool,
    gpu: Option<GpuHud>,
    /// Replaced HUDs and the presents since, released after `RETIRE_AFTER`.
    retired: Vec<(GpuHud, u32)>,
    /// The (format, mode, scale) a HUD failed to build for; not retried.
    failed: Option<(DXGI_FORMAT, u8, i32)>,
    keys: Hotkeys,
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            cpu: CpuClock::default(),
            frame_times_ms: VecDeque::with_capacity(WINDOW_SAMPLES + 8),
            hitches: VecDeque::new(),
            last_hitch: None,
            adapter: None,
            output_size: [2560, 1440],
            snapshot: None,
            changed: false,
            gpu: None,
            retired: Vec::new(),
            failed: None,
            keys: Hotkeys::default(),
        }
    }

    pub(super) fn frame(&mut self, line: bool) {
        self.keys.poll();
        let mode = mode_cell().load(Ordering::Relaxed);
        if mode == MODE_HIDDEN {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 && now.saturating_duration_since(self.last) > 2 * EVERY {
            self.since = now;
            self.last = now;
            self.worst = 0.0;
            self.before = Counters::now();
            self.cpu.sample(now);
            self.frames = 0;
        }
        let dt_ms = now.saturating_duration_since(self.last).as_secs_f64() * 1e3;
        self.last = now;
        if self.frames > 0 && dt_ms > 0.05 && dt_ms < 5000.0 {
            self.worst = self.worst.max(dt_ms);
            if self.frame_times_ms.len() >= WINDOW_SAMPLES {
                self.frame_times_ms.pop_front();
            }
            self.frame_times_ms.push_back(dt_ms as f32);
            if dt_ms >= HITCH_MS {
                self.hitches.push_back(now);
                self.last_hitch = Some((dt_ms, now));
            }
        }
        while self
            .hitches
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) > Duration::from_secs(10))
        {
            self.hitches.pop_front();
        }
        self.frames += 1;

        let elapsed = now.saturating_duration_since(self.since);
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames.max(1));
        let secs = elapsed.as_secs_f64().max(1e-4);
        let ms = secs * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);

        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;

        self.cpu.sample(now);

        let low_1pct_fps = if !self.frame_times_ms.is_empty() {
            let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let idx = ((sorted.len() as f64 * 0.99).floor() as usize).min(sorted.len() - 1);
            1e3 / f64::from(sorted[idx]).max(0.001)
        } else {
            fps
        };

        let (working_bytes, private_bytes) = process_memory();
        let [vram_budget, vram_used, _, shared_used] = host.video_memory().unwrap_or_default();
        let (sys_total, sys_avail, commit_left, mem_load_pct) = system_ram();
        let tex_alive_n = crate::resource::HOST_TEXTURES[0].load(Ordering::Relaxed);
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let vram_rt = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let vram_tex = filled_tex.max(pool_bytes);
        let [vram_buf, vram_bvh] = crate::shadow::vram_breakdown();
        let tex_q_due = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed);
        let tex_q_wait = crate::draw::HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed);
        let tex_staging = crate::texture::live_staging_bytes();
        let host_lists_alive = super::ALIVE[0].load(Ordering::Relaxed);
        let (um_ram, um_vram, um_inplace, um_refused) = crate::um::panel_counts();
        let adapter = self.adapter.get_or_insert_with(|| gpu_name(host)).clone();

        let mode_tag = if crate::pipeline::builder_runs() {
            "xmem RT".to_owned()
        } else {
            "xmem".to_owned()
        };
        let upscaler = upscaler();

        let bars_start = self.frame_times_ms.len().saturating_sub(GRAPH_BARS);
        let bars_ms: Vec<f32> = self
            .frame_times_ms
            .iter()
            .skip(bars_start)
            .copied()
            .collect();
        let overlay_us = self.cost.as_secs_f64() * 1e6 / frames;

        self.snapshot = Some(Snapshot {
            fps,
            ms,
            low_1pct_fps,
            worst_ms: self.worst.max(ms),
            hitches_10s: self.hitches.len(),
            last_hitch: self
                .last_hitch
                .map(|(hms, at)| (hms, now.saturating_duration_since(at).as_secs())),
            output_size: self.output_size,
            render_size: upscaler.render_size(self.output_size),
            upscaler,
            mode_tag,
            proc_cpu_pct: self.cpu.proc_pct,
            proc_cores: self.cpu.proc_cores,
            sys_cpu_pct: self.cpu.sys_pct,
            c,
            dropped: crate::draw::dropped_now(),
            overlay_us,
            adapter,
            cpu: cpu_name(),
            vram_used,
            vram_budget,
            shared_used,
            vram_rt,
            vram_tex,
            vram_buf,
            vram_bvh,
            tex_alive_n,
            tex_q_due,
            tex_q_wait,
            tex_staging,
            host_lists_alive,
            um_ram,
            um_vram,
            um_inplace,
            um_refused,
            private_bytes,
            working_bytes,
            sys_total,
            sys_avail,
            commit_left,
            mem_load_pct,
            bars_ms,
        });
        self.changed = true;
        self.since = now;
        self.frames = 0;
        self.worst = 0.0;
        self.cost = now.elapsed();
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        self.output_size = [width, height];
        for (_, presents) in &mut self.retired {
            *presents += 1;
        }
        self.retired
            .retain(|(_, presents)| *presents <= RETIRE_AFTER);
        let mode = mode_cell().load(Ordering::Relaxed);
        if mode == MODE_HIDDEN {
            return;
        }
        let Some(snapshot) = &self.snapshot else {
            return;
        };
        let began = Instant::now();
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();

        let advance = advance_for(height);
        let key = (format, mode, advance);
        if self.failed == Some(key) {
            return;
        }
        if self
            .gpu
            .as_ref()
            .is_none_or(|g| (g.format, g.mode, g.advance) != key)
        {
            if let Some(old) = self.gpu.take() {
                self.retired.push((old, 0));
            }
            self.gpu = GpuHud::new(host, format, mode, advance);
            self.failed = self.gpu.is_none().then_some(key);
            self.changed = true;
        }
        let Some(gpu) = &mut self.gpu else { return };
        if std::mem::take(&mut self.changed) || !gpu.initialized {
            gpu.update(snapshot);
        }

        // The edge gap follows the resolution only, so it stays the same in
        // every corner and at every F3 +/- size.
        let margin = (MARGIN * base_advance(height) + 3) / 6;
        let draw_w = gpu.w.min(width.saturating_sub(margin as u32 * 2).max(1));
        let draw_h = gpu.h.min(height.saturating_sub(margin as u32 * 2).max(1));
        let corner = CORNER.load(Ordering::Relaxed);
        let place = |size: u32, room: u32, far: bool| {
            let slack = room.saturating_sub(size) as i32;
            if far {
                (slack - margin).max(0)
            } else {
                margin.min(slack)
            }
        };
        let x = place(draw_w, width, corner & CORNER_RIGHT != 0);
        let y = place(draw_h, height, corner & CORNER_BOTTOM != 0);

        let cmd = &list.list;
        // SAFETY: open command list, live backbuffer in COPY_DEST, live HUD resources.
        unsafe {
            if std::mem::take(&mut gpu.fresh) {
                if gpu.initialized {
                    cmd.ResourceBarrier(&[transition(
                        &gpu.texture,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.uploads[gpu.turn].0),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                Width: gpu.w,
                                Height: gpu.h,
                                Depth: 1,
                                RowPitch: gpu.pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                cmd.ResourceBarrier(&[transition(
                    &gpu.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                gpu.initialized = true;
            }

            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = host.rtv(Some(back), None);
            cmd.OMSetRenderTargets(1, Some(&rtv), false, None);
            cmd.SetDescriptorHeaps(&[Some(gpu.srv_heap.clone())]);
            cmd.SetGraphicsRootSignature(&gpu.root);
            cmd.SetPipelineState(&gpu.pso);
            let dims = [
                draw_w as f32,
                draw_h as f32,
                gpu.gdi.ten_chars as f32 / 60.0,
            ];
            cmd.SetGraphicsRoot32BitConstants(0, 3, dims.as_ptr().cast(), 0);
            cmd.SetGraphicsRootDescriptorTable(
                1,
                gpu.srv_heap.GetGPUDescriptorHandleForHeapStart(),
            );
            cmd.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: x as f32,
                TopLeftY: y as f32,
                Width: draw_w as f32,
                Height: draw_h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            cmd.RSSetScissorRects(&[RECT {
                left: x,
                top: y,
                right: x + draw_w as i32,
                bottom: y + draw_h as i32,
            }]);
            cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmd.DrawInstanced(3, 1, 0, 0);
            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        self.cost += began.elapsed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(stress: bool) -> Snapshot {
        let g = |v: f64| (v * (1u64 << 30) as f64) as u64;
        let mut c = [0.0; COUNTERS];
        c[0] = if stress { 88_400.0 } else { 28_000.0 };
        c[1] = if stress { 0.0 } else { 20_100.0 };
        c[3] = 3_400.0;
        c[4] = if stress { 41_700.0 } else { 9_300.0 };
        c[6] = 2_800.0;
        c[8] = if stress { 412.6 } else { 61.2 } * (1u64 << 20) as f64;
        c[9] = if stress { 31_877.0 } else { 10_599.0 };
        let bars = (0..GRAPH_BARS)
            .map(|i| {
                let base = if stress { 70.0 } else { 30.0 };
                base * (0.8 + ((i * 37) % 11) as f32 / 20.0) + if i % 17 == 0 { 90.0 } else { 0.0 }
            })
            .collect();
        Snapshot {
            fps: if stress { 9.4 } else { 7.8 },
            ms: if stress { 106.7 } else { 128.4 },
            low_1pct_fps: if stress { 4.1 } else { 8.3 },
            worst_ms: if stress { 1250.3 } else { 238.5 },
            hitches_10s: if stress { 120 } else { 15 },
            last_hitch: Some(if stress { (1250.0, 3) } else { (239.0, 0) }),
            output_size: if stress { [3840, 2160] } else { [2560, 1440] },
            render_size: if stress { [1920, 1080] } else { [2560, 1440] },
            upscaler: if stress {
                &Upscaler {
                    scale: 0.5,
                    name: "FSR 4 Performance",
                    short: "FSR4 P",
                }
            } else {
                &Upscaler {
                    scale: 1.0,
                    name: "Built in",
                    short: "Built in",
                }
            },
            mode_tag: "xmem RT".to_owned(),
            proc_cpu_pct: if stress { 97.0 } else { 52.0 },
            proc_cores: if stress { 15.6 } else { 4.1 },
            sys_cpu_pct: if stress { 99.0 } else { 80.0 },
            c,
            dropped: if stress { 1834 } else { 0 },
            overlay_us: if stress { 1210.0 } else { 433.0 },
            adapter: if stress {
                "AMD Radeon RX 7900 XTX (RADV NAVI31)"
            } else {
                "AMD Radeon RX 9070 XT (RADV GFX1201)"
            }
            .to_owned(),
            cpu: if stress {
                "AMD Ryzen 9 7950X3D 16-Core"
            } else {
                cpu_name()
            },
            vram_used: g(if stress { 23.41 } else { 11.58 }),
            vram_budget: g(if stress { 23.98 } else { 14.52 }),
            shared_used: g(if stress { 18.02 } else { 11.66 }),
            vram_rt: g(if stress { 3.12 } else { 1.68 }),
            vram_tex: g(if stress { 17.88 } else { 6.19 }),
            vram_buf: g(if stress { 1.21 } else { 0.09 }),
            vram_bvh: g(if stress { 0.98 } else { 0.14 }),
            tex_alive_n: if stress { 1_284_551 } else { 55_128 },
            tex_q_due: if stress { 12_045 } else { 1 },
            tex_q_wait: if stress { 99_231 } else { 22_713 },
            tex_staging: if stress { 2048 } else { 327 } << 20,
            host_lists_alive: if stress { 18_450 } else { 2961 },
            um_ram: g(if stress { 31.0 } else { 9.5 }),
            um_vram: g(if stress { 12.3 } else { 2.3 }),
            um_inplace: if stress { 148_211 } else { 21_914 },
            um_refused: if stress { 2390 } else { 37 },
            private_bytes: g(if stress { 22.6 } else { 3.23 }),
            working_bytes: g(if stress { 24.1 } else { 3.29 }),
            sys_total: g(if stress { 62.7 } else { 30.4 }),
            sys_avail: g(if stress { 1.52 } else { 9.71 }),
            commit_left: g(if stress { 3.4 } else { 16.9 }),
            mem_load_pct: if stress { 97 } else { 68 },
            bars_ms: bars,
        }
    }

    fn write_bmp(path: &std::path::Path, surf: &GdiSurface) {
        let (w, h) = (surf.w, surf.h);
        let size = (w * h * 4) as usize;
        let mut out = Vec::with_capacity(54 + size);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(54 + size as u32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(w as i32).to_le_bytes());
        out.extend_from_slice(&(-(h as i32)).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]);
        // SAFETY: the DIB is `w * h * 4` bytes.
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(surf.bits, size) });
        std::fs::write(path, out).unwrap();
    }

    /// Renders the HUD with GDI into BMPs in the folder `VICTORY_PANEL_PREVIEW`
    /// names, for a look at the layout without the game:
    /// `cargo test -p victory-gpu panel::tests::preview -- --ignored`.
    #[test]
    #[ignore]
    fn preview() {
        let dir = std::path::PathBuf::from(
            std::env::var("VICTORY_PANEL_PREVIEW").unwrap_or_else(|_| ".".to_owned()),
        );
        for (name, height) in [("1080p", 1080u32), ("1440p", 1440), ("2160p", 2160)] {
            for step in [-2, 0, 2] {
                let advance = base_advance(height) + step;
                for (mode, (wide, tall), mode_name) in [
                    (MODE_FULL, FULL_SIZE, "full"),
                    (MODE_COMPACT, COMPACT_SIZE, "compact"),
                ] {
                    for stress in [false, true] {
                        let surf = GdiSurface::new(wide, tall, advance).unwrap();
                        surf.paint(&sample(stress), mode);
                        let tag = if stress { "stress" } else { "shot" };
                        write_bmp(
                            &dir.join(format!("{name}-{step:+}-{mode_name}-{tag}.bmp")),
                            &surf,
                        );
                    }
                }
            }
        }
    }
}
