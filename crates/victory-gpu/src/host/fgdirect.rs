//! Frames made by AMD's frame generation, presented by a thread of ours
//! (`VICTORY_FRAMEGEN=1` with `VICTORY_FRAMEGEN_DIRECT=1`; Claude Opus 5.5,
//! CGBJ-067). The library's side is [`crate::framegen::direct`]; why and how
//! are there.
//!
//! [`Host::present_direct`] runs on the thread that presents the title's
//! frame: the frame goes into a slot of ours (`real`, the panel drawn on it),
//! the frame before it is made into the same slot (`made`), the list is sent,
//! and the slot is handed to [`present_thread`]. That thread is the only one
//! that presents while it runs; it is stopped before the swap chain's
//! buffers are made again ([`Direct`]'s drop).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar};
use std::time::{Duration, Instant};

use super::*;

/// Slots: one being filled, one being shown, one between.
const SLOTS: usize = 3;
/// The swap chain's buffers when frames are presented this way.
pub(super) const BUFFERS_DIRECT: u32 = 3;

/// A slot's textures: the title's frame (`real`) and the frame made between
/// the one before and it (`made`); both rest in `COPY_SOURCE`.
struct Slot {
    real: ID3D12Resource,
    made: ID3D12Resource,
    /// With two planes: the made frame with the interface laid over it
    /// (what is shown); with one, unused.
    made_ui: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded; the slots are only read by
// the presenting thread (copies recorded into its own lists).
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

/// The swap chain, moved to the presenting thread (DXGI swap chains may be
/// used from any thread; only that thread presents while it runs).
struct Chain(IDXGISwapChain3);
// SAFETY: as above.
unsafe impl Send for Chain {}

/// A slot handed to the presenting thread: its list's submission, and
/// whether a frame was made.
struct Job {
    slot: usize,
    number: u64,
    made: bool,
    /// The made frame is shown from `made_ui` (two planes), else `made`.
    ui: bool,
    /// When the title's thread handed it over.
    handed: Instant,
}

struct Shared {
    job: Mutex<Option<Job>>,
    moved: Condvar,
    stop: AtomicBool,
    /// The title's running frame interval, nanoseconds, measured on its
    /// thread at every hand-over (never from what the presenting thread
    /// takes: when it skips slots that would feed its own slowness back).
    interval_ns: std::sync::atomic::AtomicU64,
    /// The last hand-over.
    handed: Mutex<Option<Instant>>,
    /// Per slot: the presenting thread holds it (took its job, last copy not
    /// sent yet), and the submission of its last copy out of it. A slot is
    /// written again only when neither the card nor the thread may still
    /// read it. (Claude Opus 5.5, CGBJ-069, after Codex's audit FG-01.)
    held: [AtomicBool; SLOTS],
    read: [std::sync::atomic::AtomicU64; SLOTS],
    /// The presenting thread is up (it set this before its loop).
    alive: AtomicBool,
    /// A wait on the card failed or timed out: frame generation stops.
    broken: AtomicBool,
    /// Real frames handed over and replaced by a newer one before the
    /// presenting thread took them (never shown), since its last line.
    replaced: std::sync::atomic::AtomicU32,
}

/// Frames presented by us: the slots and the presenting thread.
pub(super) struct Direct {
    slots: Arc<Vec<Slot>>,
    /// Lists of the title's side, each with the submission it last ran in.
    lists: Vec<(HostList, u64)>,
    /// Per slot: the submission of the list that last wrote it.
    written: [u64; SLOTS],
    next: usize,
    size: (u32, u32),
    format: DXGI_FORMAT,
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Direct {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.moved.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        // The card may still run this side's lists and the copies out of the
        // slots (a wait timed out, a resize): they are let go once every
        // submission begun by now has finished, not before.
        retire(std::mem::take(&mut self.lists));
        retire(self.slots.clone());
    }
}

/// A texture of ours of the swap chain's size and format, in `COPY_SOURCE`.
fn texture(
    device: &ID3D12Device,
    size: (u32, u32),
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size.0),
        Height: size.1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptions; the out pointer is ours.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

/// Waits until the host's fence reaches `number` (0: nothing to wait for);
/// `false` if it did not within two seconds or the fence failed (the device
/// is likely gone: `u64::MAX` is what a removed device's fence reads).
fn wait_card(host: &Host, number: u64, event: HANDLE) -> bool {
    if number == 0 {
        return true;
    }
    // SAFETY: the host's fence and our event.
    unsafe {
        let done = host.fence.GetCompletedValue();
        if done == u64::MAX {
            return false;
        }
        if done >= number {
            return true;
        }
        if host.fence.SetEventOnCompletion(number, event).is_err() {
            return false;
        }
        if WaitForSingleObject(event, 2000) != windows::Win32::Foundation::WAIT_OBJECT_0 {
            return false;
        }
        let done = host.fence.GetCompletedValue();
        done != u64::MAX && done >= number
    }
}

/// Sleeps until `until`, the last half millisecond spun.
fn sleep_until(until: Instant) {
    loop {
        let now = Instant::now();
        if now >= until {
            return;
        }
        let left = until - now;
        if left > Duration::from_micros(1500) {
            std::thread::sleep(left - Duration::from_micros(1000));
        } else if left > Duration::from_micros(500) {
            std::thread::sleep(Duration::from_micros(200));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Waits until `until`, or until a newer slot is handed over (`true` then).
#[allow(dead_code)]
fn wait_until(shared: &Shared, until: Instant) -> bool {
    let mut job = shared.job.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if job.is_some() || shared.stop.load(Ordering::Acquire) {
            return true;
        }
        let now = Instant::now();
        if now >= until {
            return false;
        }
        job = shared
            .moved
            .wait_timeout(job, until - now)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// The presenting thread: for each slot handed over, the made frame at the
/// midpoint between the last real frame and the next one expected, then the
/// real frame half an interval later; a newer slot cuts a wait short.
fn present_thread(chain: Chain, slots: Arc<Vec<Slot>>, shared: Arc<Shared>) {
    let swap_chain = chain.0;
    let Some(host) = host() else { return };
    let lists: Vec<HostList> = (0..2).filter_map(|_| host.new_list().ok()).collect();
    if lists.len() != 2 {
        tracing::warn!("frame generation (direct): no lists for the presenting thread");
        return;
    }
    for list in &lists {
        list.close();
    }
    let mut flown = [0u64; 2];
    let mut which = 0;
    // SAFETY: a plain auto-reset event, ours.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut last_real: Option<Instant> = None;
    let mut last_present: Option<Instant> = None;
    let (mut since, mut shown, mut real, mut made) = (Instant::now(), 0u32, 0u32, 0u32);
    let mut show = |source: &ID3D12Resource, slot: usize| -> bool {
        let list = &lists[which];
        if !wait_card(host, flown[which], event) {
            shared.broken.store(true, Ordering::Release);
            return false;
        }
        // SAFETY: our swap chain (only this thread presents), our list
        // (finished), our texture in COPY_SOURCE.
        unsafe {
            let index = swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return false;
            };
            list.reset();
            list.keep(source);
            list.keep(&back);
            let commands = &list.list;
            commands.ResourceBarrier(&[transition(
                &back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            commands.CopyResource(&back, source);
            commands.ResourceBarrier(&[transition(
                &back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
            list.close();
            flown[which] = host.execute_own(list);
            shared.read[slot].fetch_max(flown[which], Ordering::AcqRel);
            which ^= 1;
            drop(back);
            swap_chain.Present(0, DXGI_PRESENT(0)).is_ok()
        }
    };
    shared.alive.store(true, Ordering::Release);
    tracing::info!("frame generation (direct): presenting thread started");
    loop {
        let job = {
            let mut job = shared.job.lock().unwrap_or_else(|e| e.into_inner());
            while job.is_none() && !shared.stop.load(Ordering::Acquire) {
                job = shared.moved.wait(job).unwrap_or_else(|e| e.into_inner());
            }
            if shared.stop.load(Ordering::Acquire) {
                break;
            }
            let taken = job.take();
            // Held from the moment it is taken, under the same lock the
            // title's side picks slots under.
            if let Some(taken) = &taken {
                shared.held[taken.slot].store(true, Ordering::Release);
            }
            taken
        };
        let Some(job) = job else { continue };
        let interval = Duration::from_nanos(shared.interval_ns.load(Ordering::Acquire));
        if !wait_card(host, job.number, event) {
            shared.broken.store(true, Ordering::Release);
            shared.held[job.slot].store(false, Ordering::Release);
            break;
        }
        let slot = &slots[job.slot];
        if job.made {
            // The made frame at the midpoint after the last real one (at once
            // if the card had it ready later than that), and never sooner
            // than a quarter interval after the last present; never dropped
            // for a newer slot, which would leave the pair back to back.
            if let Some(at) = last_real {
                let mut target = at + interval / 2;
                if let Some(any) = last_present {
                    target = target.max(any + interval / 4);
                }
                sleep_until(target);
            }
            if show(if job.ui { &slot.made_ui } else { &slot.made }, job.slot) {
                shown += 1;
                made += 1;
                let at = Instant::now();
                last_present = Some(at);
                // The real frame half an interval after it; a quarter when
                // this slot waited more than two intervals since the title
                // handed it over (behind: catch up without a pair back to
                // back). A newer slot waiting is no sign of that: the card
                // ends each slot after the next one is handed over.
                let behind = at.duration_since(job.handed) > interval * 2;
                sleep_until(at + if behind { interval / 4 } else { interval / 2 });
            }
        }
        if let Some(any) = last_present {
            sleep_until(any + interval / 4);
        }
        let real_shown = show(&slot.real, job.slot);
        shared.held[job.slot].store(false, Ordering::Release);
        if real_shown {
            shown += 1;
            real += 1;
            let at = Instant::now();
            last_real = Some(at);
            last_present = Some(at);
        }
        let seconds = since.elapsed().as_secs_f64();
        if seconds >= 1.0 {
            let replaced = shared.replaced.swap(0, Ordering::Relaxed);
            crate::framegen::direct::count_shown(shown, real, made, replaced, seconds);
            (since, shown, real, made) = (Instant::now(), 0, 0, 0);
        }
    }
    for number in flown {
        wait_card(host, number, event);
    }
    // Still running if a wait timed out: let go after the card is done.
    retire(lists);
    // SAFETY: our event.
    unsafe {
        let _ = windows::Win32::Foundation::CloseHandle(event);
    }
    tracing::info!("frame generation (direct): presenting thread stopped");
}

impl Direct {
    /// Slots of `size` in `format` and the presenting thread on `swap_chain`.
    pub(super) fn new(
        host: &Host,
        swap_chain: &IDXGISwapChain3,
        size: (u32, u32),
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Direct> {
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            slots.push(Slot {
                real: texture(&host.device, size, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)?,
                made: texture(&host.device, size, format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?,
                made_ui: texture(&host.device, size, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)?,
            });
        }
        let slots = Arc::new(slots);
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            moved: Condvar::new(),
            stop: AtomicBool::new(false),
            interval_ns: std::sync::atomic::AtomicU64::new(33_000_000),
            handed: Mutex::new(None),
            held: [const { AtomicBool::new(false) }; SLOTS],
            read: [const { std::sync::atomic::AtomicU64::new(0) }; SLOTS],
            alive: AtomicBool::new(false),
            broken: AtomicBool::new(false),
            replaced: std::sync::atomic::AtomicU32::new(0),
        });
        let thread = {
            let (chain, slots, shared) = (Chain(swap_chain.clone()), slots.clone(), shared.clone());
            std::thread::Builder::new()
                .name("victory-fg-present".into())
                .spawn(move || present_thread(chain, slots, shared))
                .ok()
        };
        if thread.is_none() {
            return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
        }
        tracing::info!(width = size.0, height = size.1, format = format.0, "frame generation (direct): slots made");
        Ok(Direct {
            slots,
            lists: Vec::new(),
            written: [0; SLOTS],
            next: 0,
            size,
            format,
            shared,
            thread,
        })
    }

    pub(super) fn fits(&self, size: (u32, u32), format: DXGI_FORMAT) -> bool {
        self.size == size && self.format == format
    }
}

/// The interface plane of a two-plane frame: the texture, its state, and the
/// view formats of the base plane and of it.
pub(super) type Overlay<'a> = (&'a ID3D12Resource, D3D12_RESOURCE_STATES, DXGI_FORMAT, DXGI_FORMAT);

const COMPOSE_BASE: usize = 64;

/// Set once frame generation presented by us gave up for the run (the device
/// is gone, or it was paused [`MAX_PAUSES`] times): frames are presented as
/// before.
pub(super) static DIRECT_OFF: AtomicBool = AtomicBool::new(false);

/// After a wait on the card failed or timed out (a frame over two seconds:
/// the title's streaming stalls do that), frames are presented as before
/// until this many in a row came less than [`STEADY`] apart; then frames are
/// presented by us again. (Was: off for the rest of the run.)
const REARM_FRAMES: u32 = 120;
const STEADY: Duration = Duration::from_millis(250);
/// Pauses before frame generation presented by us gives up for the run.
const MAX_PAUSES: u32 = 8;

/// The pause: frames still to come steadily, the last one's time, pauses so far.
static PAUSE: Mutex<(u32, Option<Instant>, u32)> = Mutex::new((0, None, 0));

/// Frames presented by us stop for now (`why`): for good if the device is
/// gone or after [`MAX_PAUSES`], else until frames come steadily again.
fn pause(host: &Host, why: &str) {
    crate::framegen::direct::PAUSED.store(true, Ordering::Release);
    // SAFETY: plain queries.
    let gone = unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        || unsafe { host.fence.GetCompletedValue() } == u64::MAX;
    let mut pause = PAUSE.lock().unwrap_or_else(|e| e.into_inner());
    pause.2 += 1;
    if gone || pause.2 > MAX_PAUSES {
        DIRECT_OFF.store(true, Ordering::Release);
        tracing::warn!(why, device_gone = gone, pauses = pause.2, "frame generation (direct): off for the rest of the run; presented as before");
        return;
    }
    (pause.0, pause.1) = (REARM_FRAMES, None);
    tracing::warn!(
        why,
        pause = pause.2,
        frames = REARM_FRAMES,
        "frame generation (direct): paused, presented as before until frames come steadily again"
    );
}

/// Whether frames may be presented by us now: no pause, or this frame ends
/// one (counted here, once per frame of the title's).
fn resumed() -> bool {
    let mut pause = PAUSE.lock().unwrap_or_else(|e| e.into_inner());
    if pause.0 == 0 {
        return true;
    }
    let now = Instant::now();
    let steady = pause.1.is_some_and(|last| now - last < STEADY);
    pause.1 = Some(now);
    pause.0 = if steady { pause.0 - 1 } else { REARM_FRAMES };
    if pause.0 > 0 {
        return false;
    }
    crate::framegen::direct::rearm();
    crate::framegen::direct::PAUSED.store(false, Ordering::Release);
    tracing::info!(pause = pause.2, "frame generation (direct): frames come steadily again; presented by us again");
    true
}

impl Host {
    /// Presents the title's `texture` (in `state`, left in it) through
    /// [`Direct`]: into a slot, the frame before made, handed to the
    /// presenting thread. With an `overlay` (the interface plane) the frame
    /// is made from the base plane alone and the interface laid over both
    /// frames. `false` if it could not (presented as before then).
    pub(super) fn present_direct(
        &self,
        p: &mut Presenter,
        texture: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        overlay: Option<Overlay<'_>>,
        size: (u32, u32),
        format: DXGI_FORMAT,
    ) -> bool {
        if DIRECT_OFF.load(Ordering::Acquire) || (overlay.is_some() && p.composer.is_none()) || !resumed() {
            return false;
        }
        if p.direct.as_ref().is_some_and(|d| !d.fits(size, format)) {
            p.direct = None;
        }
        if p.direct.is_none() {
            match Direct::new(self, &p.swap_chain, size, format) {
                Ok(d) => p.direct = Some(d),
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!(error = %e, "frame generation (direct): no slots; presented as before"));
                    return false;
                }
            }
        }
        if p.direct.as_ref().is_some_and(|d| d.shared.broken.load(Ordering::Acquire)) {
            p.direct = None;
            pause(self, "a wait on the card failed or took over two seconds (presenting thread)");
            return false;
        }
        let Some(direct) = p.direct.as_mut() else { return false };
        // A slot neither the presenting thread holds nor the card may still
        // read (its last copy out and its last writing list, which also wrote
        // its composer views, have run).
        let free = {
            let pending = direct.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            // Not held by the presenting thread, and not the slot of a job
            // handed over and not taken yet (that one is replaced anyway).
            (0..SLOTS)
                .map(|i| (direct.next + i) % SLOTS)
                .find(|&i| {
                    !direct.shared.held[i].load(Ordering::Acquire)
                        && pending.as_ref().is_none_or(|j| j.slot != i)
                })
        };
        let Some(slot) = free else {
            // All held: show this frame without a made one, as before.
            return false;
        };
        direct.next = (slot + 1) % SLOTS;
        for number in [direct.shared.read[slot].load(Ordering::Acquire), direct.written[slot]] {
            if !crate::host::wait_submission_ok(number) {
                // (The caller lets the slots and thread go.)
                pause(self, "a wait on the card failed or took over two seconds (slot reuse)");
                return false;
            }
        }
        // A list whose last run has finished, or a new one.
        // SAFETY: the host's fence.
        let done = unsafe { self.fence.GetCompletedValue() };
        let index = match direct.lists.iter().position(|(_, ran)| *ran <= done) {
            Some(i) => i,
            None => {
                let Ok(list) = self.new_list() else { return false };
                list.close();
                direct.lists.push((list, 0));
                direct.lists.len() - 1
            }
        };
        let copy = &direct.lists[index].0;
        copy.reset();
        let textures = &direct.slots[slot];
        let (real, made, made_ui) = (&textures.real, &textures.made, &textures.made_ui);
        let frame = crate::framegen::direct::take_frame();
        let made_one;
        let mut made_ui_ok = true;
        const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
        );
        // SAFETY: an open list of ours; live textures in the states named.
        unsafe {
            for t in [texture, real, made, made_ui] {
                copy.keep(t);
            }
            let list = &copy.list;
            match overlay {
                Some((over, over_state, base_fmt, over_fmt)) => {
                    copy.keep(over);
                    // The base plane is read by the composer and the
                    // library; the interface by the composer.
                    let mut pre = vec![
                        transition(real, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        transition(made, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    ];
                    if state != READ {
                        pre.push(transition(texture, state, READ));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    list.ResourceBarrier(&pre);
                    let Some(composer) = p.composer.as_mut() else { return false };
                    if composer
                        .record(self, COMPOSE_BASE + 2 * slot, list, [(texture, base_fmt), (over, over_fmt)], real, size)
                        .is_err()
                    {
                        copy.close();
                        return false;
                    }
                    made_one = crate::framegen::direct::record(list, texture, made, size, frame);
                    let mut mid = vec![
                        transition(real, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
                        transition(made, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    ];
                    if made_one {
                        mid.push(transition(made_ui, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    }
                    list.ResourceBarrier(&mid);
                    if made_one {
                        let made_fmt = crate::compose::view(&made.GetDesc()).unwrap_or(base_fmt);
                        let laid = composer.record(
                            self,
                            COMPOSE_BASE + 2 * slot + 1,
                            list,
                            [(made, made_fmt), (over, over_fmt)],
                            made_ui,
                            size,
                        );
                        list.ResourceBarrier(&[transition(
                            made_ui,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        if laid.is_ok() {
                            p.panel.draw(self, copy, made_ui, size, format);
                        } else {
                            // The made frame without its interface is not shown.
                            made_ui_ok = false;
                        }
                    }
                    p.panel.draw(self, copy, real, size, format);
                    let mut post = vec![
                        transition(real, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        transition(made, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ];
                    if made_one {
                        post.push(transition(made_ui, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE));
                    }
                    if state != READ {
                        post.push(transition(texture, READ, state));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                    }
                    copy.list.ResourceBarrier(&post);
                }
                None => {
                    let mut pre = vec![transition(
                        real,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )];
                    if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                    }
                    list.ResourceBarrier(&pre);
                    list.CopyResource(real, texture);
                    if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                    }
                    // The panel goes on the frame (the made one carries it too).
                    p.panel.draw(self, copy, real, size, format);
                    copy.list.ResourceBarrier(&[
                        transition(real, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        transition(made, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    ]);
                    made_one = crate::framegen::direct::record(&copy.list, real, made, size, frame);
                    copy.list.ResourceBarrier(&[
                        transition(real, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        transition(made, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ]);
                }
            }
        }
        copy.close();
        let number = self.execute_own(copy);
        direct.lists[index].1 = number;
        direct.written[slot] = number;
        if made_one {
            crate::framegen::direct::generated(frame, number);
        }
        let now = Instant::now();
        {
            let mut handed = direct.shared.handed.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(before) = *handed {
                let between = now - before;
                if between < Duration::from_millis(250) {
                    let old = Duration::from_nanos(direct.shared.interval_ns.load(Ordering::Acquire));
                    let new = old.mul_f64(0.85) + between.mul_f64(0.15);
                    direct.shared.interval_ns.store(new.as_nanos() as u64, Ordering::Release);
                }
            }
            *handed = Some(now);
        }
        // A job not taken yet is replaced: that real frame is never shown
        // (counted for frame generation's line).
        let replaced = direct.shared.job.lock().unwrap_or_else(|e| e.into_inner()).replace(Job {
            slot,
            number,
            made: made_one && made_ui_ok,
            ui: overlay.is_some(),
            handed: now,
        });
        if replaced.is_some() {
            direct.shared.replaced.fetch_add(1, Ordering::Relaxed);
        }
        direct.shared.moved.notify_all();
        true
    }
}
