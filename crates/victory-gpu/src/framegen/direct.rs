//! Frame generation presented by us (`VICTORY_FRAMEGEN=1` with
//! `VICTORY_FRAMEGEN_DIRECT=1`; Claude Opus 5.5, CGBJ-067): AMD's frame
//! generation context alone, without its swap chain.
//!
//! **Why.** Through AMD's swap chain under Proton the generated frame left
//! 0-1 ms after the title's (MangoHud, 30.11: 40 % of the frames back to
//! back; the tester saw ~25 frames a second where ~50 were presented). The fork
//! claude-enjoyer-6205 met the same and presents both frames itself
//! (`docs/frame-generation.md`, `framegen/direct.rs`, GPL-3.0 like this
//! one); this is a small version of that design for xmem.
//!
//! **A frame.** On the thread that presents the title's frame
//! (`Host::present_planes`) the frame is copied into a texture of ours
//! (`real`) with the panel drawn on it, and into the same list go a
//! configure of the context (no swap chain, `NO_SWAPCHAIN_CONTEXT_NOTIFY`)
//! and the generation of the frame between the one before and this one
//! (`made`), when the title's upscale prepared this frame (the preparation
//! is recorded where the title's upscaler runs, [`super::prepare`]). The
//! list is sent and the slot handed to the presenting thread
//! ([`present_thread`] in `host.rs`); the title's thread goes on.
//!
//! **Pacing.** The presenting thread waits for the card to finish the slot,
//! shows `made` at the midpoint between the last real frame and the next one
//! expected (half the running interval after the last), then `real` half an
//! interval after `made`. A newer slot cuts a wait short.

use super::*;

/// `FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION` (the effect's sub-id 3).
const DISPATCH_FRAMEGEN: u64 = 0x0002_0003;
/// `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`: the configure
/// does not look for a swap chain (frame generation dispatched by us).
const NO_SWAPCHAIN_CONTEXT_NOTIFY: u32 = 1 << 3;
/// `FfxApiResourceState`.
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
const STATE_COMPUTE_READ: u32 = 1 << 2;
/// `FFX_API_RESOURCE_TYPE_TEXTURE2D`.
const TEXTURE_2D: u32 = 2;
/// `FfxApiResourceUsage`.
const USAGE_RENDER_TARGET: u32 = 1 << 0;
const USAGE_UAV: u32 = 1 << 1;
/// `FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB`.
const TRANSFER_SRGB: u32 = 0;

/// `ffxDispatchDescFrameGeneration`.
#[repr(C)]
struct DispatchFramegen {
    header: Header,
    command_list: *mut std::ffi::c_void,
    present_color: Resource,
    outputs: [Resource; 4],
    generated_frames: u32,
    reset: bool,
    transfer_function: u32,
    min_max_luminance: [f32; 2],
    rect: [i32; 4],
    frame: u64,
}
const _: () = assert!(std::mem::offset_of!(DispatchFramegen, rect) == 284);
const _: () = assert!(std::mem::offset_of!(DispatchFramegen, frame) == 304);

/// Whether frame generation is presented by us (`VICTORY_FRAMEGEN_DIRECT=1`,
/// with `VICTORY_FRAMEGEN=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::on() && std::env::var_os("VICTORY_FRAMEGEN_DIRECT").is_some_and(|v| v == "1")
    })
}

/// Set while a swap chain of the window's is presented this way: the
/// title's upscale prepares frames without AMD's swap chain.
pub(crate) static ACTIVE: AtomicBool = AtomicBool::new(false);

/// `resource` as the SDK takes it: a 2D texture, its format and size.
fn described(resource: &ID3D12Resource, state: u32, usage: u32) -> Resource {
    // SAFETY: a live resource.
    let desc = unsafe { resource.GetDesc() };
    Resource {
        resource: resource.as_raw(),
        description: [
            TEXTURE_2D,
            // A typeless texture (the title's planes) as the view the
            // composer reads it with.
            surface_format(crate::compose::view(&desc).map_or(desc.Format.0, |f| f.0)),
            desc.Width as u32,
            desc.Height,
            1,
            1,
            0,
            usage,
        ],
        state,
    }
}

/// The submissions that ran the last frames' generation, with their frame
/// identifiers (a ring of four).
static GENERATED: std::sync::Mutex<[(u64, u64); 4]> = std::sync::Mutex::new([(u64::MAX, 0); 4]);

/// Frame `frame`'s generation was sent in submission `number`.
pub(crate) fn generated(frame: u64, number: u64) {
    GENERATED.lock().unwrap_or_else(|e| e.into_inner())[(frame % 4) as usize] = (frame, number);
}

/// Before the library records anything of frame `frame` (its preparation on
/// the title's list, its generation on ours): the generation of frame
/// `frame - 2` has run on the card. The library keeps about two frames of
/// its own textures and descriptors; xmem sends work far ahead (16
/// submissions when the world streams in), and without this the library
/// wrote over what the card was still to read (30.11 23:17 and 23:20: the
/// card read address 0, device removed, twice on the stairs to the car,
/// never without frame generation).
/// `false` if that wait failed or timed out (two seconds; the card is stalled
/// or gone): the caller then records nothing of the library's for this frame,
/// since what it would write may still be read. (Was: recorded anyway.)
pub(crate) fn gate(frame: u64) -> bool {
    if frame < 2 {
        return true;
    }
    let want = frame - 2;
    let (tagged, number) = GENERATED.lock().unwrap_or_else(|e| e.into_inner())[(want % 4) as usize];
    tagged != want || crate::host::wait_submission_ok(number)
}

/// The next generation is told to reset (set when frames presented by us
/// start again after a pause: the library's frame before is from then).
static RESET_NEXT: AtomicBool = AtomicBool::new(false);

/// Frames presented by us start again after a pause ([`crate::host`]'s
/// `fgdirect`): the frame about to be handed over was prepared before or
/// during the pause and is not made; the next one is, with a reset.
pub(crate) fn rearm() {
    READY.store(0, Ordering::Release);
    RESET_NEXT.store(true, Ordering::Release);
}

/// Set while frames presented by us are paused or given up for the run: the
/// panel says `FG:OFF` then.
pub(crate) static PAUSED: AtomicBool = AtomicBool::new(false);

/// The frame about to be handed over: its identifier (the one the title's
/// upscale prepared it with), then the next one.
pub(crate) fn take_frame() -> u64 {
    FRAME.fetch_add(1, Ordering::AcqRel)
}

/// Records into `list` (open; `real` in non-pixel shader read, `made` in
/// unordered access) the frame between the one before and `real`, frame
/// `frame`. Whether a frame is made: the context is there and the title's
/// upscale prepared this frame.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    real: &ID3D12Resource,
    made: &ID3D12Resource,
    size: (u32, u32),
    frame: u64,
) -> bool {
    if FAILED.load(Ordering::Relaxed) || READY.load(Ordering::Acquire) != frame + 1 {
        return false;
    }
    let Some(api) = api() else { return false };
    if CONTEXT.load(Ordering::Acquire).is_null() {
        return false;
    }
    if !gate(frame) {
        return false;
    }
    // One call into the library at a time: the title's thread records the
    // preparation (under this lock, `super::prepare`) while this one records
    // the generation; AMD's context is not to be called from two threads at
    // once. Without it two lists failed to close at the same moment
    // (E_INVALIDARG, 01.12 02:14) and, earlier, the card read address 0.
    let _calls = FRAMEGEN.lock().unwrap_or_else(|e| e.into_inner());
    if CONTEXT.load(Ordering::Acquire).is_null() {
        return false;
    }
    let rect = [0, 0, size.0 as i32, size.1 as i32];
    let configure = ConfigureFramegen {
        header: header(CONFIGURE_FRAMEGEN),
        swap_chain: std::ptr::null_mut(),
        present_callback: std::ptr::null(),
        present_context: std::ptr::null_mut(),
        generate_callback: None,
        generate_context: std::ptr::null_mut(),
        enabled: true,
        async_workloads: false,
        hudless: NO_RESOURCE,
        flags: NO_SWAPCHAIN_CONTEXT_NOTIFY,
        only_generated: false,
        rect,
        frame,
    };
    // SAFETY: the SDK's call on the context it made.
    let r = unsafe { (api.configure)(CONTEXT.as_ptr(), (&raw const configure).cast()) };
    if r != OK {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(r, "frame generation (direct): the configure was refused"));
        return false;
    }
    let dispatch = DispatchFramegen {
        header: header(DISPATCH_FRAMEGEN),
        command_list: list.as_raw(),
        present_color: described(real, STATE_COMPUTE_READ, USAGE_RENDER_TARGET),
        outputs: [
            described(made, STATE_UNORDERED_ACCESS, USAGE_UAV | USAGE_RENDER_TARGET),
            NO_RESOURCE,
            NO_RESOURCE,
            NO_RESOURCE,
        ],
        generated_frames: 1,
        reset: RESET_NEXT.swap(false, Ordering::AcqRel),
        transfer_function: TRANSFER_SRGB,
        min_max_luminance: [0.00001, 1000.0],
        rect,
        frame,
    };
    // SAFETY: the SDK's call on its context, an open list, live textures in
    // the states named.
    let r = unsafe { (api.dispatch)(CONTEXT.as_ptr(), (&raw const dispatch).cast()) };
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!(frame, r, size = ?size, "frame generation (direct): the first frame made"));
    if r != OK {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(r, "frame generation (direct): the generation was refused"));
        return false;
    }
    true
}

/// Frames shown a second (real and made), for the panel and the log line,
/// counted by the presenting thread.
/// `skipped`: real frames replaced by a newer one before they were shown.
pub(crate) fn count_shown(shown: u32, real: u32, made: u32, skipped: u32, seconds: f64) {
    SHOWN_TENTHS.store((f64::from(shown) / seconds * 10.0).round() as u32, Ordering::Release);
    SHOWN_AT.store(now_secs(), Ordering::Release);
    tracing::info!(
        real = f64::from(real) / seconds,
        made = f64::from(made) / seconds,
        shown = f64::from(shown) / seconds,
        skipped,
        "frame generation (direct): frames a second"
    );
}
