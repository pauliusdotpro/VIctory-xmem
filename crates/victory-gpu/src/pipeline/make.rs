//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use crate::clock::Instant;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::Shader;
use super::host::{GraphicsState, HostPipeline, Refusal};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]).
    screen: bool,
    /// Why it has no host pipeline once `made` holds none ([`Refusal`] as a
    /// number), for the counts of dropped draws.
    refusal: AtomicU8,
    /// How many times the host refused it for want of memory and it was put
    /// off to be asked again ([`OUT_OF_MEMORY_RETRIES`]); while `made` is
    /// empty and this is not 0, it waits for [`Self::retry_at`] and no draw
    /// waits for it.
    oom_tries: AtomicU8,
    /// When (`crate::host::now_ms`) it is asked for again after a refusal for
    /// want of memory.
    retry_at: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(
            graphics
                .as_ref()
                .map(|g| g.describe())
                .unwrap_or_default()
                .as_bytes(),
        );
        Pending {
            screen: graphics.as_ref().is_some_and(|g| g.screen_pass()),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            refusal: AtomicU8::new(Refusal::Other as u8),
            oom_tries: AtomicU8::new(0),
            retry_at: AtomicU64::new(0),
        }
    }

    pub(crate) fn without_host() -> Pending {
        let p = Pending::new(Vec::new(), None);
        let _ = p.made.set(None);
        p.used.store(true, Ordering::Relaxed);
        p
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        // Not through `OnceLock::get_or_init`: a worker the driver's compiler
        // crashed under stays inside the call for good (see [`guard_start`]),
        // and anyone else asking would wait for it forever.
        if self.made.get().is_none() {
            let (made, refusal, out_of_memory) = if is_bad_key(&self.key) {
                SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(key = self.key, shaders = ?self.shaders, "not made: the driver's compiler crashed on it before");
                (None, Refusal::WarmBad, false)
            } else {
                let _building = crate::timeline::span("pipeline: build a host pipeline");
                let began = Instant::now();
                let made = super::prepared::restoring(&self.key, || {
                    HostPipeline::new(&self.shaders, self.graphics.as_deref())
                });
                super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                let (refusal, out_of_memory) = super::host::take_refusal();
                (made, refusal, out_of_memory)
            };
            let tries = self.oom_tries.load(Ordering::Relaxed);
            // The host refused it only for want of memory: not recorded for the
            // run, asked for again later, a few times (see `retry_after`).
            match retry_after(made.is_none() && out_of_memory, tries, oom_retry_on()) {
                Some(wait) => self.put_off(wait, tries + 1),
                None => {
                    self.refusal.store(refusal as u8, Ordering::Relaxed);
                    let _ = self.made.set(made);
                }
            }
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }

    /// The host refused it for want of memory: it is asked for again `wait` ms
    /// from now by the next draw that uses it, try `tries`. Until then its
    /// draws are dropped without waiting.
    fn put_off(&self, wait: u64, tries: u8) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                shaders = ?self.shaders,
                so_far = n,
                tries,
                "host pipeline refused for want of memory: it is asked for again {wait} ms later \
                 (at most {OUT_OF_MEMORY_RETRIES} times), its draws are dropped until then"
            );
        }
        self.retry_at
            .store(crate::host::now_ms() + wait, Ordering::Relaxed);
        self.oom_tries.store(tries, Ordering::Release);
        // Last: a draw may queue it again from here on.
        self.queue_state.store(NOT_QUEUED, Ordering::Release);
    }

    /// Whether it is put off after a refusal for want of memory: nobody waits
    /// for it, its draws are dropped until it is asked for again and made.
    fn put_off_now(&self) -> bool {
        self.made.get().is_none() && self.oom_tries.load(Ordering::Acquire) > 0
    }
}

/// How many times a pipeline the host refused for want of memory is asked for
/// again before the refusal is recorded for the run. A world's streaming runs
/// the memory out for a few seconds (VIctory-NVIDIA 0224c277: 451 pipelines
/// refused `0x8007000e` in such a burst stayed refused for the run, and 322
/// draws a frame were dropped); a card that is really full is not turned into
/// a compile loop.
const OUT_OF_MEMORY_RETRIES: u8 = 3;

/// The wait before the first retry; each one after waits twice as long as the
/// one before (1, 2, 4 s): seven seconds over all, longer than the bursts seen.
const RETRY_AFTER_MS: u64 = 1000;

/// `VICTORY_PIPELINE_OOM_RETRY=0`: a pipeline the host refused for want of
/// memory stays refused for the run, as before.
fn oom_retry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_OOM_RETRY").is_none_or(|v| v != "0"))
}

/// How long to put off a build that gave nothing before it is asked for again,
/// `None` to record it for the run: only a refusal for want of memory
/// (`out_of_memory`), with the retries on, and `tries` (put off so far) short of
/// [`OUT_OF_MEMORY_RETRIES`].
fn retry_after(out_of_memory: bool, tries: u8, on: bool) -> Option<u64> {
    (out_of_memory && on && tries < OUT_OF_MEMORY_RETRIES).then(|| RETRY_AFTER_MS << tries)
}

/// Why a draw of `p` finds no host pipeline (`super::DropReason`); `None` if
/// it has one, and its draw was dropped for something else.
pub(crate) fn drop_reason(p: &Pending) -> Option<super::DropReason> {
    use super::DropReason as D;
    Some(match p.made.get() {
        Some(Some(_)) => return None,
        None if p.oom_tries.load(Ordering::Relaxed) > 0 => D::OutOfMemoryRetry,
        None => D::NotReady,
        Some(None) => match Refusal::from_u8(p.refusal.load(Ordering::Relaxed)) {
            Refusal::Untranslated => D::Untranslated,
            Refusal::RootSignature => D::RootSignature,
            Refusal::Pipeline => D::Pipeline,
            Refusal::WarmBad => D::WarmBad,
            Refusal::Unsupported => D::Unsupported,
            Refusal::Other => D::Other,
        },
    })
}

/// Pipelines not made for being on the list of those the driver's compiler
/// crashes on.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed on (`warm-bad.txt`
/// beside the pipeline library, one key to a line, then anything; `#` begins a
/// comment), loaded on first use.
static BAD_KEYS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

fn bad_keys<R>(f: impl FnOnce(&mut std::collections::HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        let listed = super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join("warm-bad.txt")).ok())
            .unwrap_or_default();
        listed
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_whitespace().next())
            .map(str::to_owned)
            .collect()
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`) and the thread that deals with what it
/// left. The handler does the least there is: it notes where, signals, and
/// leaves the worker asleep for good. No allocation, no lock, no file: the
/// crash may have been under any of them. The watcher puts the pipeline on
/// the list of those left out (`warm-bad.txt`), says it is not made, gives
/// the worker's place in the counts back and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("victory-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught");
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    const ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != ACCESS_VIOLATION
        || record.NumberParameters < 2
        || record.ExceptionInformation[1] >= 0x10000
    {
        return CONTINUE_SEARCH;
    }
    if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
        return CONTINUE_SEARCH;
    }
    let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|c| c.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as windows_sys::Win32::Foundation::HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some((p, screens_only)) = job else {
        return;
    };
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known && let Some(dir) = super::library::folder() {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("warm-bad.txt"));
        if let Ok(mut f) = file {
            let _ = writeln!(f, "{} ended the compiler in a run: {:?}", p.key, p.shaders);
        }
    }
    p.refusal.store(Refusal::WarmBad as u8, Ordering::Relaxed);
    let _ = p.made.set(None);
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        drained();
    }
    if !spawn_worker(screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None if p.put_off_now() => Some(format!(
            "refused for want of memory, asked again later {:?}",
            p.shaders
        )),
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    std::time::Duration::from_millis(500)
}

/// As [`wait_budget`], for passes over the screen. Below the title's 30 s
/// watchdog.
fn screen_budget() -> Duration {
    std::time::Duration::from_millis(10000)
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(
                match p.made.get() {
                    Some(Some(_)) => C::FirstReady,
                    Some(None) => C::FirstRefused,
                    None => C::FirstPending,
                },
                1,
            );
        }
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() && ask(p) {
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Queues `p` for a worker; whether to wait for it. One the host refused for
/// want of memory is queued again only once its time has come, and nobody
/// waits for it: a wait of the frame's budget each frame for a pipeline that
/// may be refused again would hold every frame up.
fn ask(p: &Arc<Pending>) -> bool {
    if p.oom_tries.load(Ordering::Acquire) > 0 {
        if crate::host::now_ms() >= p.retry_at.load(Ordering::Relaxed) {
            start(p, REQUESTED);
        }
        return false;
    }
    start(p, REQUESTED);
    true
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if ask(p) {
        join(p, Duration::from_secs(8));
    }
    p.made.get().is_some_and(|made| made.is_some())
}

fn join(p: &Pending, budget: Duration) {
    let (lock, done) = &DONE;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let _ = done
        .wait_timeout_while(held, budget, |_| p.made.get().is_none() && !p.put_off_now())
        .unwrap_or_else(|e| e.into_inner());
}

pub(crate) fn ready_for_dispatch(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if let Some(made) = ready(p) {
        return Some(made);
    }
    if p.made.get().is_some() || p.put_off_now() || p.graphics.is_some() || p.shaders.is_empty() {
        return None;
    }
    const MOST: Duration = Duration::from_secs(8);
    static WAITED: AtomicU64 = AtomicU64::new(0);
    static SINCE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
    let frame = crate::frame::current();
    let began = Instant::now();
    let left = {
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let first = match *since {
            Some((of, first)) if of == frame => first,
            _ => {
                *since = Some((frame, began));
                began
            }
        };
        let left = MOST.saturating_sub(began.duration_since(first));
        if left.is_zero() {
            return None;
        }
        left
    };
    join(p, left);
    let took = began.elapsed();
    let n = WAITED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 64 || n.is_power_of_two() {
        tracing::info!(
            n,
            ms = took.as_millis() as u64,
            frame,
            shaders = ?p.shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
            "a dispatch waited for its host pipeline past the frame's budget"
        );
    }
    p.made.get()?.as_ref()
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>, compute: bool) {
    let prepare = compute;
    if !p.shaders.is_empty() && (super::library::wanted_early(&p.key) || prepare) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

struct Waited {
    frame: u64,
    spent: Duration,
    waiting: u32,
    since: Instant,
}

impl Waited {
    fn count(&mut self, now: Instant) {
        if self.waiting > 0 {
            self.spent += now.saturating_duration_since(self.since);
        }
        self.since = now;
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let screen = p.screen && screens_first();
    let budget = if screen {
        screen_budget()
    } else {
        wait_budget()
    };
    if budget.is_zero() {
        return;
    }
    static WAITED: [Mutex<Option<Waited>>; 2] = [const { Mutex::new(None) }; 2];
    let waited_of = &WAITED[usize::from(screen)];
    let started = Instant::now();
    {
        let mut waited = waited_of.lock().unwrap_or_else(|e| e.into_inner());
        let waited = waited.get_or_insert(Waited {
            frame,
            spent: Duration::ZERO,
            waiting: 0,
            since: started,
        });
        waited.count(started);
        if waited.frame != frame {
            waited.frame = frame;
            waited.spent = Duration::ZERO;
        }
        if waited.spent >= budget {
            return;
        }
        waited.waiting += 1;
    }
    let waiting = crate::timeline::span("pipeline: first use waits for a host pipeline");
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    // (Put off for want of memory while it was waited for: no longer waited.)
    while p.made.get().is_none() && !p.put_off_now() {
        let left = {
            let mut waited = waited_of.lock().unwrap_or_else(|e| e.into_inner());
            let waited = waited.as_mut().expect("set above");
            waited.count(Instant::now());
            budget.saturating_sub(waited.spent)
        };
        if left.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, left.min(Duration::from_millis(2)))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    {
        let mut waited = waited_of.lock().unwrap_or_else(|e| e.into_inner());
        let waited = waited.as_mut().expect("set above");
        waited.count(Instant::now());
        waited.waiting -= 1;
    }
    waiting.end();
    let stood = started.elapsed();
    if screen && stood > Duration::from_millis(500) {
        tracing::info!(
            ms = stood.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for"
        );
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, stood.as_micros() as u64);
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
const SLOW_LIMIT: usize = 4;

struct Ahead {
    entries: BTreeMap<(u32, u64), Arc<Pending>>,
    seq: u64,
}

impl Ahead {
    const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            seq: 0,
        }
    }

    fn push(&mut self, p: &Arc<Pending>) {
        self.entries
            .insert((super::library::rank(&p.key), self.seq), p.clone());
        self.seq += 1;
    }

    fn next_key(&mut self, position: u32) -> Option<(u32, u64)> {
        loop {
            let next = self
                .entries
                .range((position, 0)..(u32::MAX, 0))
                .next()
                .or_else(|| self.entries.first_key_value())?;
            let key = *next.0;
            if next.1.queue_state.load(Ordering::Relaxed) == EARLY {
                return Some(key);
            }
            self.entries.remove(&key);
        }
    }
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: Ahead,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`SLOW_LIMIT`]).
    slow: Ahead,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: Ahead::new(),
            slow: Ahead::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push(p);
        } else {
            self.early.push(p);
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            p = self.requested.pop_front().or_else(|| {
                let pos = super::library::position();
                let quick = self.early.next_key(pos);
                let slow = (self.slow_now < slow_limit)
                    .then(|| self.slow.next_key(pos))
                    .flatten();
                let priority = |k: (u32, u64)| (k.0 == u32::MAX, k.0 < pos, k.0);
                if let Some(k) = slow
                    && quick.is_none_or(|q| priority(k) < priority(q))
                {
                    let p = self.slow.entries.remove(&k)?;
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                    Some(p)
                } else {
                    self.early.entries.remove(&quick?)
                }
            });
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(
                WAITING.fetch_add(1, Ordering::Relaxed) + 1,
                Ordering::Relaxed,
            );
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(screens_only, SLOW_LIMIT) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked`, else two thirds of the logical
/// processors, 2 to 16. They run below the title's own threads, and a cold
/// cache queues hundreds at once.
fn worker_count(processors: usize) -> usize {
    (processors * 2 / 3).clamp(2, 16)
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count(std::thread::available_parallelism().map_or(2, |n| n.get()));
        tracing::info!(workers, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        guard_start();
        for i in 0..workers + screens {
            if spawn_worker(i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others.
fn spawn_worker(screens_only: bool) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{slot}"))
        .stack_size(8 << 20)
        .spawn(move || {
            WORKER_SLOT.set(slot);
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself.
            let lowest = !screens_only;
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest {
                    THREAD_PRIORITY_LOWEST
                } else {
                    THREAD_PRIORITY_BELOW_NORMAL
                };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                {
                    // (If the compiler crashes in here this thread never
                    // returns: `lost` does what follows for it.)
                    let _compile = Compile::begin(slot, &p, screens_only);
                    p.make();
                }
                if p.was_slow.load(Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now -= 1;
                    AVAILABLE.notify_all();
                }
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    super::library::save(false);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_count_follows_the_processors() {
        assert_eq!(worker_count(1), 2);
        assert_eq!(worker_count(24), 16);
        assert_eq!(worker_count(64), 16);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline the compiler crashed on is not made again: no compile.
    #[test]
    fn a_pipeline_on_the_bad_list_is_not_compiled() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        let before = SKIPPED_BAD.load(Ordering::Relaxed);
        p.make();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(SKIPPED_BAD.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    /// A refusal for want of memory is asked for again three times, 1, 2 and
    /// 4 s apart; any other refusal, or one with the retries off, is recorded
    /// at once.
    #[test]
    fn a_refusal_for_want_of_memory_is_asked_for_again_three_times() {
        assert_eq!(retry_after(true, 0, true), Some(1000));
        assert_eq!(retry_after(true, 1, true), Some(2000));
        assert_eq!(retry_after(true, 2, true), Some(4000));
        assert_eq!(retry_after(true, 3, true), None);
        assert_eq!(retry_after(true, 200, true), None);
        assert_eq!(retry_after(false, 0, true), None);
        assert_eq!(retry_after(true, 0, false), None);
    }

    /// Only "no memory just then" counts as such; a removed device does not.
    #[test]
    fn only_out_of_memory_results_are_retried() {
        use super::super::host::is_out_of_memory;
        assert!(is_out_of_memory(0x8007_000E_u32 as i32));
        assert!(is_out_of_memory(0x8876_017C_u32 as i32));
        assert!(!is_out_of_memory(0x8007_0057_u32 as i32)); // E_INVALIDARG
        assert!(!is_out_of_memory(0x8000_4005_u32 as i32)); // E_FAIL
        assert!(!is_out_of_memory(0x887A_0005_u32 as i32)); // DXGI_ERROR_DEVICE_REMOVED
        assert!(!is_out_of_memory(0x887A_0006_u32 as i32)); // DXGI_ERROR_DEVICE_HUNG
    }

    /// A pipeline put off for want of memory is not waited for, by a draw or
    /// by a caller that makes it now, and is not queued again before its time.
    /// Once its time has come a draw queues it again, and what that build gives
    /// is recorded (here: no host pipeline for no shaders).
    #[test]
    fn a_pipeline_put_off_for_memory_is_not_waited_for_and_is_asked_again_later() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.used.store(true, Ordering::Relaxed);
        assert_eq!(drop_reason(&p), Some(super::super::DropReason::NotReady));
        p.put_off(60_000, 1);
        assert!(p.put_off_now());
        assert_eq!(
            drop_reason(&p),
            Some(super::super::DropReason::OutOfMemoryRetry)
        );
        let began = Instant::now();
        assert!(ready(&p).is_none());
        assert!(!now(&p));
        assert!(
            began.elapsed() < Duration::from_millis(400),
            "it was waited for"
        );
        assert_eq!(
            p.queue_state.load(Ordering::Relaxed),
            NOT_QUEUED,
            "queued before its time"
        );
        p.retry_at.store(0, Ordering::Relaxed);
        assert!(ready(&p).is_none(), "a retry is not waited for either");
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
        assert!(!p.put_off_now());
        assert_eq!(drop_reason(&p), Some(super::super::DropReason::Unsupported));
    }

    /// A pipeline on the list of those the compiler crashed on counts as such.
    #[test]
    fn a_pipeline_on_the_bad_list_is_counted_as_such() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-count-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        p.make();
        assert_eq!(drop_reason(&p), Some(super::super::DropReason::WarmBad));
    }
}
