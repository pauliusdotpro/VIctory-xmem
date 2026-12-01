use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU16};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(200);
const COLD: u8 = 150;
const NEVER: u64 = 600;
const BUSY: usize = 512;
const WHOLE: usize = 64 << 20;
const READ: usize = 4096;
const PROBATION: u8 = 10;
const WARM: u8 = 2;
const RESERVE: u64 = 768 << 20;
const LOW: u64 = 384 << 20;
const RUN: usize = 16;
/// Default of [`wave`]: a pass every second tick (400 ms). Every fifth
/// (one a second) left hot pages waiting up to a second for their move.
const WAVE: u64 = 2;
/// Default of [`most`]: 512 pages (32 MiB) a pass, some 80 MiB/s with
/// [`WAVE`]. 128 pages a pass, one pass a second, moved 8 MiB/s against the
/// 4 GB of the card the title may hold: minutes to follow a scene cut.
const MOST: usize = 512;

/// Ticks between passes that move pages: `VICTORY_PAGE_PASS_MS` (rounded to
/// whole ticks, 200 ms to 5 s), else [`WAVE`].
fn wave() -> u64 {
    static ON: OnceLock<u64> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PAGE_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(WAVE, |ms| (ms / TICK.as_millis() as u64).clamp(1, 25))
    })
}

/// Pages a pass moves at most, up and down for room together:
/// `VICTORY_PAGE_MOVE_MB` (1 to 1024 MiB), else [`MOST`]. A pass's moves
/// reach the card at the kick that ends it, so more of them make that kick
/// take longer.
fn most() -> usize {
    static ON: OnceLock<usize> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PAGE_MOVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(MOST, |mb| ((mb.clamp(1, 1024) << 20) / K64 as u64) as usize)
    })
}

/// `VICTORY_PAGE_SEEN=1`: pages the card was shown and the CPU never touched
/// go up too, after the warm ones. Off unless set: on an RX 6700 XT about a
/// third of them came back down when the CPU touched them (21.2 -> 18.0 fps,
/// PedroRBC), and what reads them here is mostly our own texture refresh.
fn seen_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_SEEN").is_some_and(|v| v == "1"))
}

/// `VICTORY_PAGE_WC_ONLY=1` promotes only write-combined (GPU-only) pools to
/// VRAM and keeps CPU-cached pools (like the texture streaming pool) in RAM,
/// avoiding slow PCIe VRAM readbacks during `texture::refresh`.
fn wc_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_WC_ONLY").is_some_and(|v| v == "1"))
}

/// Which pages the governor keeps on the card: `VICTORY_PAGE_POLICY`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Policy {
    /// `old`: as before. Any first touch of a watched page by the processor
    /// brings it down at the next pass; strikes never fade, and the wait
    /// after one counts only ticks the card used the page; our readers
    /// strike pages; root views do not heat.
    Old,
    /// `touch` (the default): any touch still brings a page down, but a page
    /// on the card goes down within milliseconds (a quick pass, not the next
    /// one); a page the processor read waits in RAM by the clock (10 s,
    /// doubling to 160 s); strikes fade while a page stays up untouched and
    /// are forgotten when storage refills it; texture source pages (read by
    /// the detile on the card or by our texture readers) never go up; root
    /// views heat their first 64 KiB.
    Touch,
    /// `reads`: as [`Policy::Touch`], and a write fault keeps the page on the
    /// card (the processor writes it write-combined over the BAR); such a
    /// page is watched again every [`REARM`] ticks, and a read then brings
    /// it down.
    Reads,
}

fn parse_policy(v: Option<&str>) -> Policy {
    match v.map(str::trim) {
        Some("old") => Policy::Old,
        Some("reads") => Policy::Reads,
        _ => Policy::Touch,
    }
}

pub(crate) fn policy() -> Policy {
    static ON: OnceLock<Policy> = OnceLock::new();
    *ON.get_or_init(|| parse_policy(std::env::var("VICTORY_PAGE_POLICY").ok().as_deref()))
}

/// Ticks a page the processor touched waits in RAM before it may go up
/// again (not [`Policy::Old`]): 10 s after the first strike, doubling to
/// 160 s.
const HOLD: u16 = 50;
/// What a bulk read of ours (a texture's source, a copy) holds a page in
/// RAM for, in ticks (not [`Policy::Old`]).
const HOST_READ_HOLD: u16 = 150;
/// A page that comes down by a touch within this many ticks of going up
/// bounced.
const BOUNCE: u8 = 50;
/// Ticks between watches of a page kept on the card after a write fault
/// ([`Policy::Reads`]).
const REARM: u8 = 25;
/// What a root view heats from its address (not [`Policy::Old`]): a root
/// constant buffer whole; of a root SRV or UAV its first page.
const ROOT_HEAT: usize = 64 << 10;
/// Least time between two quick passes: each ends in a kick, which waits
/// for the card's work in flight, so at most some 20 a second.
const URGE_GAP: Duration = Duration::from_millis(50);

fn read_hold(strikes: u8) -> u16 {
    HOLD << strikes.saturating_sub(1).min(4)
}

/// Why a page on the card was touched, or a watched page in RAM struck.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Cause {
    /// No fault record: a kernel path.
    Unknown = 0,
    /// A read fault at an instruction of the title's.
    TitleRead = 1,
    /// A read fault at an instruction of ours (descriptor scans, reads at
    /// title addresses).
    OurRead = 2,
    /// One of our bulk readers through a pool window (texture refresh,
    /// copies): `read_through`, `keep_in_ram`.
    Reader = 3,
    /// A write fault, the title's or ours.
    Write = 4,
    /// Found mapped for the processor after a move up (a view could not be
    /// watched).
    Mapped = 5,
}
const CAUSES: usize = 6;

impl Cause {
    fn of(marks: u8) -> Cause {
        match (marks & CAUSE) >> 4 {
            2 => Cause::TitleRead,
            3 => Cause::OurRead,
            4 => Cause::Reader,
            5 => Cause::Write,
            6 => Cause::Mapped,
            _ => Cause::Unknown,
        }
    }
}

fn classify(fault: Option<(bool, bool)>) -> Cause {
    match fault {
        Some((true, _)) => Cause::Write,
        Some((false, true)) => Cause::OurRead,
        Some((false, false)) => Cause::TitleRead,
        None => Cause::Unknown,
    }
}

thread_local! {
    /// The fault this thread is taking ([`fault_begins`]): 1 known, 2 a
    /// write, 4 at an instruction of ours.
    static FAULT: Cell<u8> = const { Cell::new(0) };
}

/// The fault handler is about to map a page this thread touched (`write`:
/// by a write; `ours`: at an instruction of ours), for [`touched`].
pub(crate) fn fault_begins(write: bool, ours: bool) {
    FAULT.set(1 | u8::from(write) << 1 | u8::from(ours) << 2);
}

pub(crate) fn fault_ends() {
    FAULT.set(0);
}

fn fault_kind() -> Option<(bool, bool)> {
    let k = FAULT.replace(0);
    (k & 1 != 0).then_some((k & 2 != 0, k & 4 != 0))
}

/// What a fault on a page does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    /// Not watched (or a write-combined pool's).
    Ignore,
    /// On the card: down, for this cause.
    Demote(Cause),
    /// On the card, written: stays ([`Policy::Reads`]).
    KeepWritten,
    /// Watched in RAM: struck.
    Strike(Cause),
    /// Watched in RAM, written: may go up ([`Policy::Reads`]).
    Written,
}

fn on_fault(policy: Policy, flags: u8, combined: bool, cause: Cause) -> Fault {
    if combined || flags & (ON_CARD | RETIRED) == 0 {
        return Fault::Ignore;
    }
    let kept = policy == Policy::Reads && cause == Cause::Write;
    match (flags & ON_CARD != 0, kept) {
        (true, true) => Fault::KeepWritten,
        (true, false) => Fault::Demote(cause),
        (false, true) => Fault::Written,
        (false, false) => Fault::Strike(cause),
    }
}

/// A page on the card as a tick sees it.
#[derive(Clone, Copy, Default)]
struct CardPage {
    combined: bool,
    touched: bool,
    /// A view of it is mapped for the processor.
    mapped: bool,
    wrote: bool,
    age: u8,
    settled: bool,
    pressed: bool,
    since: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnCard {
    Down,
    /// Watch it again ([`Policy::Reads`]: kept up after a write).
    Rearm,
    Cold,
    /// May go for room.
    Spare,
    Stay,
}

fn card_verdict(policy: Policy, p: CardPage) -> OnCard {
    if !p.combined {
        let written = policy == Policy::Reads && p.wrote;
        if p.touched || (p.mapped && !written) {
            return OnCard::Down;
        }
        if p.mapped && p.since % REARM == 0 {
            return OnCard::Rearm;
        }
    }
    if p.age >= COLD && p.age != u8::MAX || p.age == u8::MAX && p.settled {
        OnCard::Cold
    } else if p.pressed {
        OnCard::Spare
    } else {
        OnCard::Stay
    }
}

/// A hot page in RAM (heated last tick, on at least [`WARM`] ticks lately)
/// with a view, as a tick sees it.
#[derive(Clone, Copy, Default)]
struct RamPage {
    combined: bool,
    flags: u8,
    marks: u8,
    quiet: u8,
    hold: u16,
    /// A view of it is mapped for the processor.
    mapped: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InRam {
    Up,
    /// Mapped for the processor: watch it first.
    Retire,
    /// Being watched.
    Wait,
    /// Mapped again while watched.
    Strike,
    /// Texture source: stays in RAM.
    Texture,
    /// The processor touched it lately.
    Held,
}

fn ram_verdict(policy: Policy, p: RamPage) -> InRam {
    if p.combined {
        return InRam::Up;
    }
    if policy != Policy::Old {
        if p.marks & TEXTURE != 0 {
            return InRam::Texture;
        }
        if p.hold != 0 {
            return InRam::Held;
        }
        if policy == Policy::Reads && p.mapped && p.marks & WROTE != 0 && p.flags & RETIRED == 0 {
            // Only written while watched: the move up watches it again.
            return InRam::Up;
        }
    }
    if p.flags & RETIRED != 0 && p.mapped {
        InRam::Strike
    } else if p.quiet != 0 {
        InRam::Wait
    } else if p.mapped {
        InRam::Retire
    } else {
        InRam::Up
    }
}

const RETIRES: usize = 48;
const VIEWS: usize = 4;
const MOST_POOLS: usize = 255;

const ON_CARD: u8 = 1;
const RETIRED: u8 = 2;
const CROWDED: u8 = 4;
const TOUCHED: u8 = 8;
const STRIKES: u8 = 0xf0;

/// [`Paged::marks`]: read by the card as a texture's source (the detile on
/// the card, `gpu_at_cold`) or by our texture readers (`keep_in_ram`);
/// cleared when storage refills the page.
const TEXTURE: u8 = 1;
/// Written by the processor since it was last watched (a write fault).
const WROTE: u8 = 2;
/// Read by the processor since storage last filled it (a strike or a bulk
/// read of ours).
const READ_LATELY: u8 = 4;
/// Why the page was touched on the card or last struck: [`Cause`] + 1.
const CAUSE: u8 = 0x70;

const UP: usize = 0;
const DOWN_COLD: usize = 1;
const DOWN_ROOM: usize = 2;
const DOWN_TOUCHED: usize = 3;
const RETIRINGS: usize = 4;
const STRUCK: usize = 5;
const MOVE_MICROS: usize = 6;
const WAITING: usize = 7;
const HEATED: usize = 8;
const NOT_PLACED: usize = 9;
const HELD_BACK: usize = 10;
const FREE_MB: usize = 11;
const UP_SEEN: usize = 12;
/// Of [`UP`]: pages that were watched first (mapped for the processor
/// before), and pages written while watched ([`Policy::Reads`]).
const UP_WATCHED: usize = 13;
const UP_WRITTEN: usize = 14;
/// Pages brought down after a touch, by [`Cause`].
const DOWN_BY: usize = 15;
/// Of those, the ones that had been up less than [`BOUNCE`] ticks.
const BOUNCED: usize = DOWN_BY + CAUSES;
/// Write faults on pages on the card that kept them there.
const KEPT_WRITTEN: usize = BOUNCED + 1;
/// Pages kept up after a write watched again.
const REARMED: usize = BOUNCED + 2;
/// Quick passes that brought touched pages down between ticks.
const URGENT_PASSES: usize = BOUNCED + 3;
/// Bytes of title memory the card was shown, summed over ticks, on the
/// card and in RAM, and the ticks.
const HEAT_CARD: usize = BOUNCED + 4;
const HEAT_RAM: usize = BOUNCED + 5;
const TICKS: usize = BOUNCED + 6;
/// Hot pages last tick that stayed in RAM: texture source, read lately.
const HELD_TEXTURE: usize = BOUNCED + 7;
const HELD_READ: usize = BOUNCED + 8;
/// Faults on watched pages (on the card, or in RAM being watched), by
/// [`Cause`].
const FAULT_BY: usize = BOUNCED + 9;
const COUNTERS: usize = FAULT_BY + CAUSES;

struct Paged {
    window: usize,
    bytes: u64,
    opened: u64,
    combined: AtomicBool,
    age: Box<[AtomicU8]>,
    hits: Box<[AtomicU8]>,
    flags: Box<[AtomicU8]>,
    quiet: Box<[AtomicU8]>,
    views: Box<[AtomicU32]>,
    /// [`TEXTURE`], [`WROTE`], [`READ_LATELY`], [`CAUSE`].
    marks: Box<[AtomicU8]>,
    /// Ticks left before a page the processor read may go up (not
    /// [`Policy::Old`]).
    hold: Box<[AtomicU16]>,
    /// Ticks on the card (from 128 again after 255).
    since: Box<[AtomicU8]>,
}

impl Paged {
    fn pages(&self) -> usize {
        self.flags.len()
    }

    fn page_bytes(&self, index: usize) -> u64 {
        (self.bytes - (index * K64) as u64).min(K64 as u64)
    }

    fn views_of(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        self.views[index * VIEWS..(index + 1) * VIEWS]
            .iter()
            .map(|v| v.load(Ordering::Acquire) as usize)
            .filter(|&v| v != 0)
            .map(|v| v << 16)
    }
}

static POOLS: RwLock<Vec<Option<Arc<Paged>>>> = RwLock::new(Vec::new());
static HEAT: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];
static FORWARD: [AtomicU32; PAGES] = [const { AtomicU32::new(0) }; PAGES];
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// A page on the card was touched: the governor brings it down now.
static URGENT: AtomicBool = AtomicBool::new(false);
static GOVERNOR: OnceLock<std::thread::Thread> = OnceLock::new();
/// [`HEAT_CARD`], [`HEAT_RAM`], [`TICKS`] at the last line.
static LAST_LINE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SAMPLING: AtomicBool = AtomicBool::new(false);
static SEEN: [AtomicU64; 1 << 13] = [const { AtomicU64::new(0) }; 1 << 13];
static ROUND: AtomicU64 = AtomicU64::new(0);
static BUSY_TICKS: AtomicU64 = AtomicU64::new(0);

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

fn pool(id: usize) -> Option<Arc<Paged>> {
    POOLS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(id)
        .cloned()
        .flatten()
}

fn forward(page: usize) -> Option<(usize, usize)> {
    match FORWARD.get(page)?.load(Ordering::Acquire) {
        0 => None,
        word => Some(((word >> 24) as usize - 1, (word & 0xff_ffff) as usize)),
    }
}

pub(super) fn takes(id: usize, bytes: u64) -> bool {
    id < MOST_POOLS && bytes.div_ceil(K64 as u64) <= 0xff_ffff
}

pub(super) fn opened(id: usize, window: usize, bytes: u64, card: bool, combined: bool) {
    let pages = bytes.div_ceil(K64 as u64) as usize;
    let bytes_of = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Box<[AtomicU8]>>();
    let paged = Arc::new(Paged {
        window,
        bytes,
        opened: BUSY_TICKS.load(Ordering::Relaxed),
        combined: AtomicBool::new(combined),
        age: (0..pages).map(|_| AtomicU8::new(u8::MAX)).collect(),
        hits: bytes_of(pages),
        flags: (0..pages)
            .map(|_| AtomicU8::new(if card { ON_CARD } else { 0 }))
            .collect(),
        quiet: bytes_of(pages),
        views: (0..pages * VIEWS).map(|_| AtomicU32::new(0)).collect(),
        marks: bytes_of(pages),
        hold: (0..pages).map(|_| AtomicU16::new(0)).collect(),
        since: (0..pages).map(|_| AtomicU8::new(128)).collect(),
    });
    let mut pools = POOLS.write().unwrap_or_else(|e| e.into_inner());
    if pools.len() <= id {
        pools.resize(id + 1, None);
    }
    pools[id] = Some(paged);
    drop(pools);
    if !ACTIVE.swap(true, Ordering::AcqRel) {
        let spawned = std::thread::Builder::new()
            .name("page residency".into())
            .spawn(govern);
        if spawned.is_err() {
            ACTIVE.store(false, Ordering::Release);
        }
    }
}

pub(super) fn closed(id: usize) -> Option<u64> {
    let paged = POOLS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(id)
        .and_then(Option::take)?;
    Some(
        (0..paged.pages())
            .filter(|&index| paged.flags[index].load(Ordering::Acquire) & ON_CARD != 0)
            .map(|index| paged.page_bytes(index))
            .sum(),
    )
}

pub(super) fn combined(id: usize) {
    if let Some(paged) = pool(id) {
        paged.combined.store(true, Ordering::Release);
    }
}

pub(super) fn shown(id: usize, offset: u64, len: usize, at: usize) {
    let Some(paged) = pool(id) else {
        return;
    };
    let first = (offset / K64 as u64) as usize;
    for k in 0..len.div_ceil(K64) {
        let (index, page) = (first + k, (at >> 16) + k);
        if index >= paged.pages() || page >= PAGES {
            break;
        }
        FORWARD[page].store(((id as u32 + 1) << 24) | index as u32, Ordering::Release);
        let slots = &paged.views[index * VIEWS..(index + 1) * VIEWS];
        let placed = slots.iter().any(|slot| {
            let held = slot.load(Ordering::Acquire);
            held == page as u32
                || (held == 0
                    && slot
                        .compare_exchange(0, page as u32, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok())
        });
        if !placed {
            paged.flags[index].fetch_or(CROWDED, Ordering::AcqRel);
        }
        if paged.flags[index].load(Ordering::Acquire) & ON_CARD != 0 {
            mark_vram(page << 16, K64, true);
        }
    }
}

pub(super) fn hidden(id: usize, offset: u64, len: usize, at: usize) {
    let paged = pool(id);
    let first = (offset / K64 as u64) as usize;
    for k in 0..len.div_ceil(K64) {
        let (index, page) = (first + k, (at >> 16) + k);
        if page >= PAGES {
            break;
        }
        let word = ((id as u32 + 1) << 24) | index as u32;
        let _ = FORWARD[page].compare_exchange(word, 0, Ordering::AcqRel, Ordering::Acquire);
        let Some(paged) = paged.as_ref().filter(|p| index < p.pages()) else {
            continue;
        };
        for slot in &paged.views[index * VIEWS..(index + 1) * VIEWS] {
            let _ = slot.compare_exchange(page as u32, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }
    mark_vram(at, len, false);
}

pub(crate) fn heat(at: usize, len: usize) {
    if len == 0 || len >= WHOLE || at >= SPACE.1 || !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let (first, last) = (at >> 16, (at.saturating_add(len).min(SPACE.1) - 1) >> 16);
    for word in first / 64..=last / 64 {
        let low = if word == first / 64 { first % 64 } else { 0 };
        let high = if word == last / 64 { last % 64 } else { 63 };
        let mask = (u64::MAX << low) & (u64::MAX >> (63 - high));
        if HEAT[word].load(Ordering::Relaxed) & mask != mask {
            HEAT[word].fetch_or(mask, Ordering::Relaxed);
        }
    }
}

/// The card is given a root view at `at` (`lazy::want_onward`): its first
/// [`ROOT_HEAT`] bytes heat (not [`Policy::Old`]). Its length is not known
/// there; a root constant buffer is no longer.
pub(crate) fn heat_root(at: usize) {
    if at != 0 && policy() != Policy::Old {
        heat(at, ROOT_HEAT);
    }
}

/// Each page of title memory `[at, at + len)` that is a page of a paged
/// pool, with its pool and index.
fn each_page(at: usize, len: usize, mut f: impl FnMut(&Paged, usize)) {
    if len == 0 || at >= SPACE.1 || !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let first = at >> 16;
    let last = (at.saturating_add(len).min(SPACE.1) - 1) >> 16;
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    let mut cached: Option<(usize, &Arc<Paged>)> = None;
    for page in first..=last {
        let Some((id, index)) = forward(page) else {
            continue;
        };
        let paged = match cached {
            Some((cid, p)) if cid == id => p,
            _ => {
                let Some(p) = pools.get(id).and_then(Option::as_ref) else {
                    continue;
                };
                cached = Some((id, p));
                p
            }
        };
        if index < paged.pages() {
            f(paged, index);
        }
    }
}

/// The card reads `[at, at + len)` as a texture's source (`gpu_at_cold`):
/// its pages are texture source, kept in RAM (not [`Policy::Old`]) until
/// storage fills them again.
pub(crate) fn cold_read(at: usize, len: usize) {
    each_page(at, len, |paged, index| {
        if paged.marks[index].load(Ordering::Relaxed) & TEXTURE == 0 {
            paged.marks[index].fetch_or(TEXTURE, Ordering::AcqRel);
        }
    });
}

/// Storage filled `[at, at + len)` (`watch::stream_completed`): what its
/// pages hold is new, so what was learnt of the old is forgotten (not
/// [`Policy::Old`]: strikes and holds; texture and read marks always).
pub(crate) fn refilled(at: usize, len: usize) {
    let fresh = policy() != Policy::Old;
    each_page(at, len, |paged, index| {
        if paged.marks[index].load(Ordering::Relaxed) & (TEXTURE | READ_LATELY) != 0 {
            paged.marks[index].fetch_and(!(TEXTURE | READ_LATELY), Ordering::AcqRel);
        }
        if fresh {
            if paged.flags[index].load(Ordering::Relaxed) & STRIKES != 0 {
                paged.flags[index].fetch_and(!STRIKES, Ordering::AcqRel);
            }
            paged.hold[index].store(0, Ordering::Relaxed);
        }
    });
}

/// Notes why a page was touched, if nothing is noted yet.
fn note_cause(paged: &Paged, index: usize, cause: Cause) {
    let _ = paged.marks[index].fetch_update(Ordering::AcqRel, Ordering::Relaxed, |m| {
        (m & CAUSE == 0).then_some(m | (cause as u8 + 1) << 4)
    });
}

/// A page on the card was touched: the governor brings it down now, not at
/// its next pass (not [`Policy::Old`]).
fn urge() {
    if policy() != Policy::Old
        && !URGENT.swap(true, Ordering::AcqRel)
        && let Some(governor) = GOVERNOR.get()
    {
        governor.unpark();
    }
}

/// A page touched on the card came down: counted by why, and as a bounce if
/// it had been up only a little while.
fn came_down(paged: &Paged, index: usize) {
    count(DOWN_BY + Cause::of(paged.marks[index].load(Ordering::Relaxed)) as usize, 1);
    if paged.since[index].load(Ordering::Relaxed) < BOUNCE {
        count(BOUNCED, 1);
    }
    paged.marks[index].fetch_and(!(WROTE | CAUSE), Ordering::AcqRel);
}

pub fn window_on_card(at: usize, len: usize) -> bool {
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    pools
        .iter()
        .flatten()
        .find(|p| at >= p.window && at - p.window < p.bytes as usize)
        .is_some_and(|p| {
            let first = (at - p.window) / K64;
            let last = ((at - p.window + len.max(1) - 1) / K64).min(p.pages() - 1);
            (first..=last).any(|index| p.flags[index].load(Ordering::Relaxed) & ON_CARD != 0)
        })
}

pub(crate) fn sampling() -> bool {
    SAMPLING.load(Ordering::Relaxed)
}

pub(crate) fn fresh(key: u64) -> bool {
    let hash = (key ^ ROUND.load(Ordering::Relaxed)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let (word, bit) = ((hash >> 40) as usize & (SEEN.len() - 1), 1u64 << (hash >> 58));
    SEEN[word].load(Ordering::Relaxed) & bit == 0
        && SEEN[word].fetch_or(bit, Ordering::Relaxed) & bit == 0
}

fn placed(paged: &Paged, index: usize, card: bool) {
    let was = if card {
        paged.flags[index].fetch_or(ON_CARD, Ordering::AcqRel)
    } else {
        paged.flags[index].fetch_and(!ON_CARD, Ordering::AcqRel)
    };
    if (was & ON_CARD != 0) == card {
        return;
    }
    let bytes = paged.page_bytes(index);
    if card {
        LIVE_VRAM.fetch_add(bytes, Ordering::Relaxed);
        STATS[1].fetch_add(bytes, Ordering::Relaxed);
        STATS[0].fetch_sub(bytes, Ordering::Relaxed);
    } else {
        LIVE_VRAM.fetch_sub(bytes, Ordering::Relaxed);
        STATS[0].fetch_add(bytes, Ordering::Relaxed);
        STATS[1].fetch_sub(bytes, Ordering::Relaxed);
    }
    for view in paged.views_of(index) {
        mark_vram(view, K64, card);
    }
}

fn kick() {
    if let Some(um) = get() {
        let started = Instant::now();
        um.place(0, 0, 0, false, false);
        count(MOVE_MICROS, started.elapsed().as_micros() as u64);
    }
}

fn place(paged: &Paged, first: usize, n: usize, card: bool, later: bool) -> bool {
    let Some(um) = get() else {
        return false;
    };
    let len = (n * K64).min((paged.bytes - (first * K64) as u64) as usize);
    let started = Instant::now();
    let moved = um.place(paged.window, (first * K64) as u64, len, card, later);
    count(MOVE_MICROS, started.elapsed().as_micros() as u64);
    if !moved {
        count(NOT_PLACED, n as u64);
        return false;
    }
    for index in first..first + n {
        placed(paged, index, card);
    }
    true
}

pub(super) fn touched(at: usize) {
    let cause = classify(fault_kind());
    let Some((id, index)) = forward(at >> 16) else {
        return;
    };
    let Some(paged) = pool(id).filter(|p| index < p.pages()) else {
        return;
    };
    let flags = paged.flags[index].load(Ordering::Acquire);
    let fault = on_fault(policy(), flags, paged.combined.load(Ordering::Relaxed), cause);
    if fault != Fault::Ignore {
        count(FAULT_BY + cause as usize, 1);
    }
    match fault {
        Fault::Ignore => {}
        Fault::Demote(cause) => {
            note_cause(&paged, index, cause);
            paged.flags[index].fetch_or(TOUCHED, Ordering::AcqRel);
            urge();
        }
        Fault::KeepWritten => {
            paged.marks[index].fetch_or(WROTE, Ordering::AcqRel);
            count(KEPT_WRITTEN, 1);
        }
        Fault::Written => {
            paged.marks[index].fetch_or(WROTE, Ordering::AcqRel);
            paged.flags[index].fetch_and(!RETIRED, Ordering::AcqRel);
        }
        Fault::Strike(_) => strike(&paged, index),
    }
}

/// Quiet period (in 200 ms ticks) applied when the host reads non-WC pages
/// (such as streamed textures), long enough to span `AUDIT_FRAMES` without
/// permanently locking pages that are later reused for GPU-only buffers.
const HOST_READ_QUIET: u8 = 100;

fn mark_host_read(at: usize, len: usize, keep_ram: bool, texture: bool) {
    let fresh = policy() != Policy::Old;
    each_page(at, len, |paged, index| {
        if paged.combined.load(Ordering::Relaxed) {
            return;
        }
        if texture && paged.marks[index].load(Ordering::Relaxed) & TEXTURE == 0 {
            paged.marks[index].fetch_or(TEXTURE, Ordering::AcqRel);
        }
        let flags = paged.flags[index].load(Ordering::Relaxed);
        if flags & ON_CARD != 0 {
            if flags & TOUCHED == 0 {
                note_cause(paged, index, Cause::Reader);
                paged.flags[index].fetch_or(TOUCHED, Ordering::AcqRel);
                urge();
            }
            return;
        }
        if !keep_ram {
            return;
        }
        if fresh {
            if paged.marks[index].load(Ordering::Relaxed) & READ_LATELY == 0 {
                paged.marks[index].fetch_or(READ_LATELY, Ordering::AcqRel);
            }
            if paged.hold[index].load(Ordering::Relaxed) < HOST_READ_HOLD {
                paged.hold[index].store(HOST_READ_HOLD, Ordering::Relaxed);
            }
            return;
        }
        if flags & STRIKES == 0 {
            let mut demoted = false;
            let _ = paged.flags[index].fetch_update(Ordering::AcqRel, Ordering::Relaxed, |f| {
                if f & ON_CARD != 0 {
                    demoted = true;
                    (f & TOUCHED == 0).then_some(f | TOUCHED)
                } else if f & STRIKES == 0 {
                    Some((f & !RETIRED) | (1 << 4))
                } else {
                    None
                }
            });
            if demoted {
                return;
            }
        }
        if paged.quiet[index].load(Ordering::Relaxed) < HOST_READ_QUIET {
            paged.quiet[index].store(HOST_READ_QUIET, Ordering::Relaxed);
        }
    });
}

pub(crate) fn read_through(at: usize, len: usize) {
    if len < 64 {
        return;
    }
    mark_host_read(at, len, len >= READ, false);
}

/// Our texture readers read `[at, at + len)`, a texture's source.
pub(crate) fn keep_in_ram(at: usize, len: usize) {
    mark_host_read(at, len, true, true);
}

pub(crate) fn watched(at: usize) -> bool {
    forward(at >> 16).is_some_and(|(id, index)| {
        pool(id).is_some_and(|paged| {
            index < paged.pages()
                && !paged.combined.load(Ordering::Relaxed)
                && paged.flags[index].load(Ordering::Relaxed) & (ON_CARD | RETIRED) != 0
        })
    })
}

fn strike(paged: &Paged, index: usize) {
    let flags = paged.flags[index].load(Ordering::Acquire);
    let strikes = ((flags & STRIKES) >> 4).saturating_add(1).min(15);
    paged.flags[index].store(
        (flags & !(RETIRED | TOUCHED | STRIKES)) | strikes << 4,
        Ordering::Release,
    );
    if policy() == Policy::Old {
        paged.quiet[index].store(
            (u32::from(PROBATION) << strikes.min(5)).min(255) as u8,
            Ordering::Release,
        );
    } else {
        // Held by the clock, not by the card's use; then watched again.
        paged.quiet[index].store(0, Ordering::Release);
        paged.hold[index].store(read_hold(strikes), Ordering::Release);
        paged.marks[index].fetch_or(READ_LATELY, Ordering::AcqRel);
    }
    count(STRUCK, 1);
}

struct Move {
    id: usize,
    index: usize,
    weight: u8,
}

fn runs(mut moves: Vec<Move>, most: usize) -> Vec<(usize, usize, usize)> {
    moves.sort_unstable_by(|a, b| b.weight.cmp(&a.weight));
    moves.truncate(most);
    moves.sort_unstable_by_key(|m| (m.id, m.index));
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for m in moves {
        match runs.last_mut() {
            Some((id, first, n)) if *id == m.id && *first + *n == m.index && *n < RUN => *n += 1,
            _ => runs.push((m.id, m.index, 1)),
        }
    }
    runs
}

fn govern() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let policy = policy();
    tracing::info!(
        ?policy,
        "page residency: VICTORY_PAGE_POLICY (old, touch, reads)"
    );
    let mut ticks = 0u64;
    if policy == Policy::Old {
        loop {
            std::thread::sleep(TICK);
            ticks += 1;
            tick(ticks);
        }
    }
    let _ = GOVERNOR.set(std::thread::current());
    let mut next = Instant::now() + TICK;
    let mut quick: Option<Instant> = None;
    loop {
        let now = Instant::now();
        let gap = quick.map_or(Duration::ZERO, |at| URGE_GAP.saturating_sub(now - at));
        if URGENT.load(Ordering::Acquire) && gap.is_zero() {
            URGENT.store(false, Ordering::Release);
            quick = Some(now);
            demote_now();
            continue;
        }
        if now >= next {
            ticks += 1;
            tick(ticks);
            next = (next + TICK).max(Instant::now());
            continue;
        }
        let wait = next - now;
        std::thread::park_timeout(if URGENT.load(Ordering::Acquire) {
            wait.min(gap)
        } else {
            wait
        });
    }
}

/// Brings the pages touched on the card down now, between ticks (not
/// [`Policy::Old`]): a title thread that reads one reads it over the BAR
/// until it is down. The page is not watched again on the way down (the
/// processor just touched it), only struck: held in RAM.
fn demote_now() {
    if !moves() {
        return;
    }
    let pools: Vec<(usize, Arc<Paged>)> = POOLS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .enumerate()
        .filter_map(|(id, p)| Some((id, p.clone()?)))
        .collect();
    let mut touched: Vec<Move> = Vec::new();
    for (id, paged) in &pools {
        if paged.combined.load(Ordering::Relaxed) {
            continue;
        }
        for (index, flags) in paged.flags.iter().enumerate() {
            if flags.load(Ordering::Relaxed) & (ON_CARD | TOUCHED) == ON_CARD | TOUCHED {
                touched.push(Move {
                    id: *id,
                    index,
                    weight: 0,
                });
            }
        }
    }
    if touched.is_empty() {
        return;
    }
    count(URGENT_PASSES, 1);
    let by_id = |id: usize| pools.iter().find(|(i, _)| *i == id).map(|(_, p)| p);
    let runs = runs(touched, usize::MAX);
    let moving = lazy::moving();
    for &(id, first, n) in &runs {
        if let Some(paged) = by_id(id) {
            for index in first..first + n {
                for view in paged.views_of(index) {
                    lazy::moves(view);
                }
            }
        }
    }
    let mut moved = 0u64;
    for (id, first, n) in runs {
        let Some(paged) = by_id(id) else {
            continue;
        };
        if !place(paged, first, n, false, true) {
            continue;
        }
        moved += n as u64;
        count(DOWN_TOUCHED, n as u64);
        for index in first..first + n {
            came_down(paged, index);
            strike(paged, index);
        }
    }
    drop(moving);
    if moved != 0 {
        kick();
    }
}

fn tick(ticks: u64) {
    let pools: Vec<(usize, Arc<Paged>)> = POOLS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .enumerate()
        .filter_map(|(id, p)| Some((id, p.clone()?)))
        .collect();
    SAMPLING.store(ticks.is_multiple_of(2), Ordering::Relaxed);
    if ticks.is_multiple_of(2) {
        ROUND.fetch_add(0x632b_e59b_d9b4_e019, Ordering::Relaxed);
        for word in &SEEN {
            word.store(0, Ordering::Relaxed);
        }
    }
    let by_id = |id: usize| pools.iter().find(|(i, _)| *i == id).map(|(_, p)| p);
    let mut warm: Vec<(&Arc<Paged>, usize)> = Vec::new();
    for (w, word) in HEAT.iter().enumerate() {
        if word.load(Ordering::Relaxed) == 0 {
            continue;
        }
        let mut bits = word.swap(0, Ordering::Relaxed);
        while bits != 0 {
            let page = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let Some((id, index)) = forward(page) else {
                continue;
            };
            if let Some(paged) = by_id(id).filter(|p| index < p.pages()) {
                warm.push((paged, index));
            }
        }
    }
    let heated = warm.len() as u64;
    let busy = warm.len() >= BUSY;
    if busy {
        let busy_ticks = BUSY_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
        for (_, paged) in &pools {
            for age in paged.age.iter() {
                let a = age.load(Ordering::Relaxed);
                if a < u8::MAX - 1 {
                    age.store(a + 1, Ordering::Relaxed);
                }
            }
            if busy_ticks.is_multiple_of(32) {
                for hits in paged.hits.iter() {
                    let h = hits.load(Ordering::Relaxed);
                    if h != 0 {
                        hits.store(h / 2, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    let (mut heat_card, mut heat_ram) = (0, 0);
    for (paged, index) in warm {
        paged.age[index].store(0, Ordering::Relaxed);
        let h = paged.hits[index].load(Ordering::Relaxed);
        paged.hits[index].store(h.saturating_add(1), Ordering::Relaxed);
        if paged.flags[index].load(Ordering::Relaxed) & ON_CARD != 0 {
            heat_card += paged.page_bytes(index);
        } else {
            heat_ram += paged.page_bytes(index);
        }
    }
    count(HEATED, heated);
    count(HEAT_CARD, heat_card);
    count(HEAT_RAM, heat_ram);
    count(TICKS, 1);
    let policy = policy();
    let fresh = policy != Policy::Old;
    let Some(um) = get() else {
        return;
    };
    let Some((_, room)) = um.vram else {
        return;
    };
    let Some((total, used)) = um.usage() else {
        return;
    };
    let free = total.saturating_sub(used);
    COUNTS[FREE_MB].store(free >> 20, Ordering::Relaxed);
    let live = LIVE_VRAM.load(Ordering::Relaxed);
    let (mut up, mut cold, mut on_card): (Vec<Move>, Vec<Move>, Vec<Move>) = Default::default();
    let mut reached: Vec<Move> = Vec::new();
    // Below the heat: pages the card has asked for by address (`lazy::want`,
    // descriptors, records, mirrors, ranges of 64 MiB and more that `heat`
    // leaves out) and the CPU never touched; they go up after the warm ones.
    let mut seen: Vec<Move> = Vec::new();
    let pressed = free < LOW || live > room;
    let only_wc = wc_only();
    let max_seen = most();
    let want_seen = !only_wc && seen_on() && ticks.is_multiple_of(wave()) && !pressed && moves();
    let mut retires = RETIRES;
    let (mut held_texture, mut held_read) = (0u64, 0u64);
    for (id, paged) in &pools {
        let combined = paged.combined.load(Ordering::Relaxed);
        if only_wc && !combined {
            continue;
        }
        let settled = BUSY_TICKS.load(Ordering::Relaxed).saturating_sub(paged.opened) >= NEVER;
        for index in 0..paged.pages() {
            let flags = paged.flags[index].load(Ordering::Relaxed);
            let age = paged.age[index].load(Ordering::Relaxed);
            if flags & ON_CARD != 0 {
                let mut since = paged.since[index].load(Ordering::Relaxed);
                since = if since == u8::MAX {
                    // Up a while and untouched: a strike fades.
                    if fresh && flags & STRIKES != 0 && flags & TOUCHED == 0 {
                        paged.flags[index].fetch_sub(1 << 4, Ordering::AcqRel);
                    }
                    128
                } else {
                    since + 1
                };
                paged.since[index].store(since, Ordering::Relaxed);
                let m = Move {
                    id: *id,
                    index,
                    weight: age,
                };
                let touched = flags & TOUCHED != 0;
                let page = CardPage {
                    combined,
                    touched,
                    mapped: !combined && !touched && touched_by_processor(paged, index),
                    wrote: paged.marks[index].load(Ordering::Relaxed) & WROTE != 0,
                    age,
                    settled,
                    pressed,
                    since,
                };
                match card_verdict(policy, page) {
                    OnCard::Down => {
                        if !touched {
                            note_cause(paged, index, Cause::Mapped);
                        }
                        reached.push(m);
                    }
                    OnCard::Rearm => {
                        if retires != 0 && moves() {
                            retires -= 1;
                            let views: Vec<usize> = paged.views_of(index).collect();
                            if views.iter().all(|&view| {
                                lazy::state(view) != lazy::Kind::Real || crate::watch::retire(view)
                            }) {
                                paged.marks[index].fetch_and(!WROTE, Ordering::AcqRel);
                                count(REARMED, 1);
                            }
                        }
                    }
                    OnCard::Cold => cold.push(m),
                    OnCard::Spare => on_card.push(m),
                    OnCard::Stay => {}
                }
                continue;
            }
            let hold = if fresh {
                let hold = paged.hold[index].load(Ordering::Relaxed);
                if hold != 0 {
                    paged.hold[index].store(hold - 1, Ordering::Relaxed);
                }
                hold
            } else {
                0
            };
            let hits = paged.hits[index].load(Ordering::Relaxed);
            if age > 1 || hits < WARM {
                if flags & RETIRED != 0 && age >= COLD {
                    paged.flags[index].fetch_and(!RETIRED, Ordering::AcqRel);
                }
                if want_seen
                    && !combined
                    && seen.len() < max_seen
                    && flags & (CROWDED | RETIRED | STRIKES) == 0
                    && paged.quiet[index].load(Ordering::Relaxed) == 0
                    && (!fresh
                        || hold == 0 && paged.marks[index].load(Ordering::Relaxed) & TEXTURE == 0)
                    && seen_untouched(paged, index)
                {
                    seen.push(Move {
                        id: *id,
                        index,
                        weight: 0,
                    });
                }
                continue;
            }
            if !combined && (flags & CROWDED != 0 || paged.views_of(index).next().is_none()) {
                continue;
            }
            let quiet = paged.quiet[index].load(Ordering::Relaxed);
            let page = RamPage {
                combined,
                flags,
                marks: paged.marks[index].load(Ordering::Relaxed),
                quiet,
                hold,
                mapped: !combined && touched_by_processor(paged, index),
            };
            match ram_verdict(policy, page) {
                InRam::Up => up.push(Move {
                    id: *id,
                    index,
                    weight: hits,
                }),
                InRam::Strike => strike(paged, index),
                InRam::Wait => paged.quiet[index].store(quiet - 1, Ordering::Relaxed),
                InRam::Retire => {
                    if retires != 0 && flags & STRIKES != STRIKES && moves() {
                        retires -= 1;
                        let views: Vec<usize> = paged.views_of(index).collect();
                        if views.iter().all(|&view| {
                            lazy::state(view) != lazy::Kind::Real || crate::watch::retire(view)
                        }) {
                            paged.flags[index].fetch_or(RETIRED, Ordering::AcqRel);
                            paged.quiet[index].store(PROBATION, Ordering::Relaxed);
                            count(RETIRINGS, 1);
                        }
                    }
                }
                InRam::Texture => held_texture += 1,
                InRam::Held => held_read += 1,
            }
        }
    }
    COUNTS[HELD_TEXTURE].store(held_texture, Ordering::Relaxed);
    COUNTS[HELD_READ].store(held_read, Ordering::Relaxed);
    if !ticks.is_multiple_of(wave()) {
        return;
    }
    let mut budget = most();
    let mut plan: Vec<(Vec<(usize, usize, usize)>, bool, usize)> = Vec::new();
    let mut planned = |moves: Vec<Move>, most: usize, card: bool, what: usize, budget: &mut usize| {
        let runs = runs(moves, most.min(*budget));
        let pages: usize = runs.iter().map(|run| run.2).sum();
        *budget = budget.saturating_sub(pages);
        plan.push((runs, card, what));
        pages as u64
    };
    let mut freed = 0;
    let struck: Vec<(usize, usize)> = reached.iter().map(|m| (m.id, m.index)).collect();
    if !reached.is_empty() {
        let most = reached.len();
        let mut all = usize::MAX;
        freed += planned(reached, most, false, DOWN_TOUCHED, &mut all) * K64 as u64;
    }
    if pressed && moves() {
        let need = LOW.saturating_sub(free).max(live.saturating_sub(room));
        let most = (need.div_ceil(K64 as u64) as usize).max(RUN);
        cold.append(&mut on_card);
        freed += planned(std::mem::take(&mut cold), most, false, DOWN_ROOM, &mut budget) * K64 as u64;
    }
    count(WAITING, up.len() as u64);
    if !pressed && moves() {
        let live = LIVE_VRAM.load(Ordering::Relaxed);
        let space = room
            .saturating_sub(live)
            .min((free + freed).saturating_sub(RESERVE));
        let mut most = (space / K64 as u64) as usize;
        let lacking = up.len().min(budget).saturating_sub(most);
        if lacking != 0 {
            most += planned(std::mem::take(&mut cold), lacking, false, DOWN_COLD, &mut budget) as usize;
        }
        COUNTS[HELD_BACK].store(up.len().saturating_sub(most) as u64, Ordering::Relaxed);
        let warm = planned(up, most, true, UP, &mut budget) as usize;
        let left = most.saturating_sub(warm);
        if !seen.is_empty() && left != 0 && budget != 0 {
            planned(seen, left, true, UP_SEEN, &mut budget);
        }
    }
    for (runs, card, _) in &plan {
        for &(id, first, n) in runs {
            let Some(paged) = by_id(id) else {
                continue;
            };
            for index in first..first + n {
                let views: Vec<usize> = paged
                    .views_of(index)
                    .filter(|&view| lazy::state(view) == lazy::Kind::Real)
                    .collect();
                if !views.is_empty()
                    && views.iter().all(|&view| crate::watch::retire(view))
                    && !card
                {
                    paged.flags[index].fetch_or(RETIRED, Ordering::AcqRel);
                    paged.quiet[index].store(PROBATION, Ordering::Relaxed);
                }
                for view in paged.views_of(index) {
                    lazy::moves(view);
                }
            }
        }
    }
    let mut moved = 0u64;
    let moving = lazy::moving();
    for (runs, card, what) in plan {
        for (id, first, n) in runs {
            let Some(paged) = by_id(id) else {
                continue;
            };
            if !place(paged, first, n, card, true) {
                continue;
            }
            moved += n as u64;
            count(what, n as u64);
            if what == DOWN_TOUCHED {
                for index in first..first + n {
                    came_down(paged, index);
                }
            }
            if card {
                for index in first..first + n {
                    paged.since[index].store(0, Ordering::Relaxed);
                }
            }
            if card && !paged.combined.load(Ordering::Relaxed) {
                for index in first..first + n {
                    let marks = paged.marks[index].fetch_and(!(WROTE | CAUSE), Ordering::AcqRel);
                    let flags = paged.flags[index].fetch_and(!RETIRED, Ordering::AcqRel);
                    if what == UP && marks & WROTE != 0 {
                        count(UP_WRITTEN, 1);
                    } else if what == UP && flags & RETIRED != 0 {
                        count(UP_WATCHED, 1);
                    }
                    if touched_by_processor(paged, index) && place(paged, index, 1, false, true) {
                        count(DOWN_TOUCHED, 1);
                        note_cause(paged, index, Cause::Mapped);
                        came_down(paged, index);
                        strike(paged, index);
                    }
                }
            }
        }
    }
    for (id, index) in struck {
        if let Some(paged) = by_id(id) {
            strike(paged, index);
        }
    }
    // Every placement of the pass is told and every view it retired is
    // marked: the guard goes before the kick. The kick is where the kernel
    // moves the pages (and waits up to a second for that): under the guard,
    // every title thread that touched a page for the first time meanwhile
    // (`lazy::materialize`), any page, waited for the whole move. Now only
    // a thread that touches a page being moved waits, in the kernel.
    drop(moving);
    if moved != 0 {
        kick();
    }
}

fn touched_by_processor(paged: &Paged, index: usize) -> bool {
    paged
        .views_of(index)
        .any(|view| lazy::state(view) != lazy::Kind::Pending)
}

fn seen_untouched(paged: &Paged, index: usize) -> bool {
    let mut any_seen = false;
    for view in paged.views_of(index) {
        match lazy::untouched_seen(view) {
            Some(seen) => any_seen |= seen,
            None => return false,
        }
    }
    any_seen
}

fn moves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGES").is_none_or(|v| v != "0"))
}

pub(super) fn line() -> Option<String> {
    if !ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let n: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let (mut pages, mut card) = (0usize, 0usize);
    for (id, paged) in pools.iter().enumerate() {
        let Some(paged) = paged else {
            continue;
        };
        let on = paged
            .flags
            .iter()
            .filter(|f| f.load(Ordering::Relaxed) & ON_CARD != 0)
            .count();
        let warm = paged
            .age
            .iter()
            .filter(|a| a.load(Ordering::Relaxed) < COLD)
            .count();
        let struck = paged
            .flags
            .iter()
            .filter(|f| f.load(Ordering::Relaxed) & STRIKES != 0)
            .count();
        let held = paged
            .hold
            .iter()
            .filter(|h| h.load(Ordering::Relaxed) != 0)
            .count();
        let texture = paged
            .marks
            .iter()
            .filter(|m| m.load(Ordering::Relaxed) & TEXTURE != 0)
            .count();
        pages += paged.pages();
        card += on;
        if paged.pages() >= 64 {
            use std::fmt::Write;
            let _ = write!(
                text,
                " {id}{}:{}/{}/{}/{}/{}/{}",
                if paged.combined.load(Ordering::Relaxed) {
                    "w"
                } else {
                    ""
                },
                on * K64 >> 20,
                warm * K64 >> 20,
                struck * K64 >> 20,
                held * K64 >> 20,
                texture * K64 >> 20,
                paged.bytes >> 20
            );
        }
    }
    let mb = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    let [card_before, ram_before, ticks_before] =
        [HEAT_CARD, HEAT_RAM, TICKS].map(|i| LAST_LINE[i - HEAT_CARD].load(Ordering::Relaxed));
    for (k, i) in [HEAT_CARD, HEAT_RAM, TICKS].into_iter().enumerate() {
        LAST_LINE[k].store(n[i], Ordering::Relaxed);
    }
    let lately = n[TICKS].saturating_sub(ticks_before).max(1);
    let down = |cause: Cause| n[DOWN_BY + cause as usize];
    let faults = |cause: Cause| n[FAULT_BY + cause as usize];
    let ups = n[UP] + n[UP_SEEN];
    let policy = format!(
        "; policy {:?}: up {} never mapped for the processor, {} after watching, {} written while watched, {} seen; down when touched: {} read by the title, {} read by our code, {} read by our readers, {} written, {} found mapped, {} other; {} of them bounced (up less than {} s; {:.0}% of the pages moved up); faults on watched pages: {} title reads, {} our reads, {} writes, {} other; {} write faults kept on the card, {} re-watched, {} quick passes; hot pages left in RAM last tick: {} texture source, {} touched by the processor lately; title memory the card was shown per tick lately: {:.1} MB on the card, {:.1} MB in RAM; pools (MB on the card/read by the card lately/struck/held in RAM/texture source/all):",
        policy(),
        ups.saturating_sub(n[UP_WATCHED] + n[UP_WRITTEN] + n[UP_SEEN]),
        n[UP_WATCHED],
        n[UP_WRITTEN],
        n[UP_SEEN],
        down(Cause::TitleRead),
        down(Cause::OurRead),
        down(Cause::Reader),
        down(Cause::Write),
        down(Cause::Mapped),
        down(Cause::Unknown),
        n[BOUNCED],
        u64::from(BOUNCE) * TICK.as_millis() as u64 / 1000,
        n[BOUNCED] as f64 * 100.0 / ups.max(1) as f64,
        faults(Cause::TitleRead),
        faults(Cause::OurRead),
        faults(Cause::Write),
        faults(Cause::Unknown) + faults(Cause::Reader) + faults(Cause::Mapped),
        n[KEPT_WRITTEN],
        n[REARMED],
        n[URGENT_PASSES],
        n[HELD_TEXTURE],
        n[HELD_READ],
        mb(n[HEAT_CARD].saturating_sub(card_before)) / lately as f64,
        mb(n[HEAT_RAM].saturating_sub(ram_before)) / lately as f64,
    );
    Some(format!(
        "page residency: {} MB of {} MB of paged title memory on the card, card room for the title {} MB, {} MB of the card free; since the start {} pages moved up ({} of them seen by the card, never touched by the CPU), {} down cold, {} down for room, {} down when the processor touched them, {} taken from the processor to watch, {} touched while watched or up, {} not moved by the driver, {:.1} s moving; {} pages wait for room{policy}{text}",
        card * K64 >> 20,
        pages * K64 >> 20,
        get().and_then(|um| um.vram).map_or(0, |v| v.1 >> 20),
        n[FREE_MB],
        n[UP] + n[UP_SEEN],
        n[UP_SEEN],
        n[DOWN_COLD],
        n[DOWN_ROOM],
        n[DOWN_TOUCHED],
        n[RETIRINGS],
        n[STRUCK],
        n[NOT_PLACED],
        n[MOVE_MICROS] as f64 / 1e6,
        n[HELD_BACK],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Policy; 3] = [Policy::Old, Policy::Touch, Policy::Reads];

    #[test]
    fn residency_policy_parses() {
        assert_eq!(parse_policy(None), Policy::Touch);
        assert_eq!(parse_policy(Some("old")), Policy::Old);
        assert_eq!(parse_policy(Some(" reads ")), Policy::Reads);
        assert_eq!(parse_policy(Some("touch")), Policy::Touch);
        assert_eq!(parse_policy(Some("nonsense")), Policy::Touch);
    }

    #[test]
    fn residency_fault_kind_classifies() {
        assert_eq!(classify(None), Cause::Unknown);
        assert_eq!(classify(Some((false, false))), Cause::TitleRead);
        assert_eq!(classify(Some((false, true))), Cause::OurRead);
        assert_eq!(classify(Some((true, false))), Cause::Write);
        assert_eq!(classify(Some((true, true))), Cause::Write);
        fault_begins(true, false);
        assert_eq!(fault_kind(), Some((true, false)));
        assert_eq!(fault_kind(), None, "a fault's kind is taken once");
        fault_begins(false, true);
        fault_ends();
        assert_eq!(fault_kind(), None);
    }

    #[test]
    fn residency_cause_round_trips_through_marks() {
        for cause in [
            Cause::Unknown,
            Cause::TitleRead,
            Cause::OurRead,
            Cause::Reader,
            Cause::Write,
            Cause::Mapped,
        ] {
            let marks = TEXTURE | WROTE | (cause as u8 + 1) << 4;
            assert_eq!(marks & !CAUSE, TEXTURE | WROTE);
            assert_eq!(Cause::of(marks), cause);
        }
        assert_eq!(Cause::of(0), Cause::Unknown);
    }

    #[test]
    fn residency_fault_unwatched_or_combined_is_ignored() {
        for policy in ALL {
            assert_eq!(on_fault(policy, 0, false, Cause::TitleRead), Fault::Ignore);
            assert_eq!(on_fault(policy, CROWDED, false, Cause::Write), Fault::Ignore);
            assert_eq!(on_fault(policy, ON_CARD, true, Cause::TitleRead), Fault::Ignore);
            assert_eq!(on_fault(policy, RETIRED, true, Cause::Write), Fault::Ignore);
        }
    }

    #[test]
    fn residency_fault_on_card_read_always_demotes() {
        for policy in ALL {
            for cause in [Cause::TitleRead, Cause::OurRead, Cause::Unknown] {
                assert_eq!(on_fault(policy, ON_CARD, false, cause), Fault::Demote(cause));
            }
        }
    }

    #[test]
    fn residency_fault_write_keeps_page_up_only_with_reads() {
        assert_eq!(
            on_fault(Policy::Old, ON_CARD, false, Cause::Write),
            Fault::Demote(Cause::Write)
        );
        assert_eq!(
            on_fault(Policy::Touch, ON_CARD, false, Cause::Write),
            Fault::Demote(Cause::Write)
        );
        assert_eq!(
            on_fault(Policy::Reads, ON_CARD, false, Cause::Write),
            Fault::KeepWritten
        );
        assert_eq!(
            on_fault(Policy::Reads, RETIRED, false, Cause::Write),
            Fault::Written
        );
        assert_eq!(
            on_fault(Policy::Touch, RETIRED, false, Cause::Write),
            Fault::Strike(Cause::Write)
        );
        assert_eq!(
            on_fault(Policy::Reads, RETIRED, false, Cause::TitleRead),
            Fault::Strike(Cause::TitleRead)
        );
    }

    fn card() -> CardPage {
        CardPage {
            age: 0,
            since: 1,
            ..Default::default()
        }
    }

    #[test]
    fn residency_card_page_touched_or_mapped_goes_down() {
        for policy in ALL {
            let touched = CardPage {
                touched: true,
                ..card()
            };
            assert_eq!(card_verdict(policy, touched), OnCard::Down);
            let mapped = CardPage {
                mapped: true,
                ..card()
            };
            assert_eq!(card_verdict(policy, mapped), OnCard::Down);
            assert_eq!(card_verdict(policy, card()), OnCard::Stay);
            // A write-combined pool's pages stay whatever the processor does.
            let combined = CardPage {
                combined: true,
                touched: true,
                mapped: true,
                ..card()
            };
            assert_eq!(card_verdict(policy, combined), OnCard::Stay);
        }
    }

    #[test]
    fn residency_card_page_written_stays_and_is_watched_again() {
        let written = CardPage {
            mapped: true,
            wrote: true,
            ..card()
        };
        assert_eq!(card_verdict(Policy::Old, written), OnCard::Down);
        assert_eq!(card_verdict(Policy::Touch, written), OnCard::Down);
        assert_eq!(card_verdict(Policy::Reads, written), OnCard::Stay);
        let due = CardPage {
            since: REARM,
            ..written
        };
        assert_eq!(card_verdict(Policy::Reads, due), OnCard::Rearm);
        let read_later = CardPage {
            touched: true,
            ..written
        };
        assert_eq!(card_verdict(Policy::Reads, read_later), OnCard::Down);
    }

    #[test]
    fn residency_card_page_cold_and_spare() {
        for policy in ALL {
            let cold = CardPage {
                age: COLD,
                ..card()
            };
            assert_eq!(card_verdict(policy, cold), OnCard::Cold);
            let never = CardPage {
                age: u8::MAX,
                ..card()
            };
            assert_eq!(card_verdict(policy, never), OnCard::Stay);
            let settled = CardPage {
                settled: true,
                ..never
            };
            assert_eq!(card_verdict(policy, settled), OnCard::Cold);
            let pressed = CardPage {
                pressed: true,
                ..card()
            };
            assert_eq!(card_verdict(policy, pressed), OnCard::Spare);
        }
    }

    #[test]
    fn residency_ram_page_old_rules_unchanged() {
        let p = RamPage::default();
        assert_eq!(ram_verdict(Policy::Old, p), InRam::Up);
        let mapped = RamPage { mapped: true, ..p };
        assert_eq!(ram_verdict(Policy::Old, mapped), InRam::Retire);
        let watching = RamPage {
            flags: RETIRED,
            quiet: PROBATION,
            ..p
        };
        assert_eq!(ram_verdict(Policy::Old, watching), InRam::Wait);
        let struck = RamPage {
            flags: RETIRED,
            mapped: true,
            ..p
        };
        assert_eq!(ram_verdict(Policy::Old, struck), InRam::Strike);
        // The old policy knows no texture marks, holds or writes.
        let marked = RamPage {
            marks: TEXTURE | WROTE,
            hold: 7,
            ..p
        };
        assert_eq!(ram_verdict(Policy::Old, marked), InRam::Up);
        let combined = RamPage {
            combined: true,
            marks: TEXTURE,
            mapped: true,
            ..p
        };
        for policy in ALL {
            assert_eq!(ram_verdict(policy, combined), InRam::Up);
        }
    }

    #[test]
    fn residency_ram_page_texture_and_read_stay_in_ram() {
        for policy in [Policy::Touch, Policy::Reads] {
            let texture = RamPage {
                marks: TEXTURE,
                ..Default::default()
            };
            assert_eq!(ram_verdict(policy, texture), InRam::Texture);
            let held = RamPage {
                hold: 1,
                ..Default::default()
            };
            assert_eq!(ram_verdict(policy, held), InRam::Held);
            let free = RamPage::default();
            assert_eq!(ram_verdict(policy, free), InRam::Up);
            let mapped = RamPage {
                mapped: true,
                ..Default::default()
            };
            assert_eq!(ram_verdict(policy, mapped), InRam::Retire);
        }
    }

    #[test]
    fn residency_ram_page_written_while_watched_goes_up_with_reads() {
        let written = RamPage {
            marks: WROTE,
            mapped: true,
            ..Default::default()
        };
        assert_eq!(ram_verdict(Policy::Reads, written), InRam::Up);
        assert_eq!(ram_verdict(Policy::Touch, written), InRam::Retire);
        let still_watched = RamPage {
            flags: RETIRED,
            ..written
        };
        assert_eq!(ram_verdict(Policy::Reads, still_watched), InRam::Strike);
    }

    #[test]
    fn residency_read_hold_doubles_to_a_cap() {
        assert_eq!(read_hold(0), HOLD);
        assert_eq!(read_hold(1), HOLD);
        assert_eq!(read_hold(2), HOLD * 2);
        assert_eq!(read_hold(5), HOLD * 16);
        assert_eq!(read_hold(15), HOLD * 16);
    }

    #[test]
    fn residency_runs_rank_by_weight_and_join_neighbours() {
        let m = |id, index, weight| Move { id, index, weight };
        let moves = vec![m(1, 4, 1), m(1, 2, 9), m(1, 3, 8), m(2, 0, 7), m(1, 9, 0)];
        assert_eq!(runs(moves, 3), vec![(1, 2, 2), (2, 0, 1)]);
        let long: Vec<Move> = (0..RUN + 1).map(|i| m(0, i, 1)).collect();
        assert_eq!(runs(long, usize::MAX), vec![(0, 0, RUN), (0, RUN, 1)]);
    }
}
