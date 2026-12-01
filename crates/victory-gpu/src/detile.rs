//! Title textures detiled on the card (`VICTORY_GPU_DETILE=1`; off by
//! default, and then nothing here runs).
//!
//! A host copy made or made again (`crate::texture`, `Staging`) is filled
//! from title memory, which holds the texture in the console's tiled layout.
//! On the CPU that is a read of every byte (over the bus for pages the
//! residency moved to the card's memory), a hash and a detile into the
//! staging buffer; turning the camera makes again thousands of host copies
//! that were let go, 15-24 MB of them a frame. Here the card does it: title
//! memory is already a buffer the card reads in place (`crate::um`, the
//! unified mirror), so a compute shader reads the tiled bytes from there and
//! writes them, laid out as the host texture's copyable footprints, into a
//! slice of a ring in the card's memory, from which `CopyTextureRegion`s
//! fill the texture. The CPU reads no texel.
//!
//! What goes this way: a fill of the whole texture (the first, or one after
//! a write) of a single-sampled texture in a mode without pipe or bank XOR,
//! with elements of 4 bytes or more (block compression included), wholly in
//! the mirror and shown to the card; in a list's prelude, or (textures
//! picked by index, `texture::ahead`) on our threads' compute queue ahead of
//! the lists. [`Why`] counts first fills that went the CPU's way and why,
//! [`Cause`] what the CPU still reads and detiles.
//!
//! The shader copies by table (`victory_formats::texture::Layout::copy_table`):
//! the runs the CPU's detile copies, the column runs once and the rows once,
//! cached by layout, mip, slice and pitches in a buffer of upload memory. An
//! array slice of a thin layout without XOR is slice 0's table moved by
//! whole slices. After skornuta's `detile.rs` (victory-memory-stack patch
//! 0003, from fxceless's fork, `3461f52`), which read from a ring the CPU
//! filled; this one reads title memory where it is.
//!
//! Guarded textures the card filled are audited by the card too ([`probe`]):
//! a hash of every KiB of the memory, read back once the card has run it,
//! compared with the one taken ahead of the fill. The CPU reads no texel for
//! that either.
//!
//! `VICTORY_GPU_DETILE_VERIFY=<n>`: up to `n` fills a second are read back
//! and compared with the CPU's detile of the same memory, and `n` probes a
//! second with the CPU's hash of it; a difference with the memory changed
//! under the check (a second read differs, or its mapping changed) is told
//! apart as a race.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use victory_formats::texture::{CopyTable, Dimension, Layout};
use windows::Win32::Graphics::Direct3D12::*;

/// Whether textures are detiled on the card (`VICTORY_GPU_DETILE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_DETILE").is_some_and(|v| v == "1"))
}

/// Fills (and probes) a second read back and compared
/// (`VICTORY_GPU_DETILE_VERIFY`; 0: none; `all`: every one).
fn verify_per_second() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("VICTORY_GPU_DETILE_VERIFY").unwrap_or_default();
        if v.trim() == "all" {
            return u64::MAX;
        }
        v.trim().parse().unwrap_or(0)
    })
}

/// A switch of the detile that is on unless set to `0`.
fn switch(var: &str) -> bool {
    std::env::var_os(var).is_none_or(|v| v != "0")
}

/// `VICTORY_GPU_DETILE_AHEAD_QUEUE=0`: the ahead threads (`texture::ahead`)
/// keep their copy queue and fill on the CPU, as without the switch.
pub(crate) fn ahead_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && switch("VICTORY_GPU_DETILE_AHEAD_QUEUE"))
}

/// `VICTORY_GPU_DETILE_REFILL=0`: only first fills go to the card; a fill
/// of a host copy filled before (after a write, a first look, an audit) is
/// the CPU's.
pub(crate) fn refills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_GPU_DETILE_REFILL"))
}

/// `VICTORY_GPU_DETILE_PICKED=0`: textures picked by index in the lists are
/// filled on the CPU (those ahead of the lists go by
/// `VICTORY_GPU_DETILE_AHEAD_QUEUE`).
pub(crate) fn picked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_GPU_DETILE_PICKED"))
}

/// How a fill of a texture picked by index (which nothing checks again) is
/// confirmed (`VICTORY_GPU_DETILE_CONFIRM`): a probe of its memory goes
/// ahead of the fill in the same list, and is compared with a second probe
/// (`probe`, the default) taken at a later submission, or with the CPU's
/// hash of the memory once it has landed (`cpu`); a difference has the
/// texture's slots looked at again, which fills it anew. `0`: none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Confirm {
    Off,
    Probe,
    Cpu,
}

pub(crate) fn confirm() -> Confirm {
    static MODE: OnceLock<Confirm> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_GPU_DETILE_CONFIRM")
            .unwrap_or_default()
            .trim()
        {
            "0" => Confirm::Off,
            "cpu" => Confirm::Cpu,
            _ => Confirm::Probe,
        }
    })
}

/// Megabytes from `var`, `default` unset, clamped to `[least, most]`, in
/// bytes.
fn mb(var: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        .clamp(least, most)
        << 20
}

/// Why a first fill went the CPU's way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Why {
    /// Multisampled, or in a mode with pipe or bank XOR.
    Shape,
    /// Elements of 1 or 2 bytes (their narrow levels are not in words).
    Narrow,
    /// Memory neither write-watched nor guarded: its bytes are hashed at
    /// every check. (Such memory is no view of ours, `crate::watch`, and
    /// so has no mapping the card is shown, `crate::um::holds`.)
    Untracked,
    /// Guarded, but a level's views are not all guarded.
    Unsealed,
    /// Not wholly in a mirror of title memory on the card.
    NotMirrored,
    /// A 64 KiB page of it has no mapping of ours (not there, or memory
    /// only the CPU sees): nothing the card could read.
    NotShown,
    /// A lazily bound page of it is not shown to the card (`um::lazy`).
    Hidden,
    /// The layout has no table.
    NoTable,
    /// A table not in whole 32-bit words.
    Unaligned,
    /// The buffer of tables is full.
    Tables,
    /// A table reaches outside the memory or the subresource.
    Bounds,
    /// The host texture's footprint is not the layout's mip (in elements,
    /// rows or depth): the card's fill would not write every byte the copy
    /// reads.
    Footprint,
    /// Larger than the ring, or than the shader's offsets.
    TooBig,
    /// The ring has no room now.
    Full,
    /// The ring or the shader could not be made.
    NotReady,
}

const WHYS: [&str; 15] = [
    "shape",
    "narrow",
    "untracked",
    "unsealed",
    "not mirrored",
    "not shown",
    "hidden",
    "no table",
    "unaligned",
    "tables full",
    "bounds",
    "footprint",
    "too big",
    "ring full",
    "not ready",
];

/// Since the start: fills on the card and their bytes of title memory,
/// dispatches; fills checked, skipped (written since), differing, raced;
/// first fills the CPU's, by [`Why`], and their bytes of title memory;
/// fills on the card that were refills, and those of them ahead of the
/// lists; probes checked, differing, raced.
static STATS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
const CARD: usize = 0;
const CARD_BYTES: usize = 1;
const DISPATCHES: usize = 2;
const CHECKED: usize = 3;
const SKIPPED: usize = 4;
const DIFFERED: usize = 5;
const DIFFERED_UNTRACKED: usize = 6;
const RACED: usize = 7;
const WHY_AT: usize = 8;
const REFUSED_BYTES: usize = 23;
const REFILLS: usize = 24;
const AHEAD_FILLS: usize = 25;
const PROBES: usize = 26;
const PROBE_BYTES: usize = 27;
const PROBES_CHECKED: usize = 28;
const PROBES_DIFFERED: usize = 29;
const PROBES_RACED: usize = 30;
const PEAK: usize = 31;

/// Fills of textures picked by index confirmed by a second probe or the
/// CPU's hash: the same, differed (filled again), not confirmed (a probe
/// failed, or too many waiting).
static CONFIRMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What memory a first fill is from, whichever way it goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Write-watched (`crate::watch::writes`, the kernel's bits).
    Watched,
    /// Guarded view memory.
    Guarded,
    /// Picked by index for one upload in a list (`Staging::once`): filled
    /// once, never checked again.
    Picked,
    /// Picked by index, filled ahead of the lists (`texture::ahead`).
    Ahead,
    /// Neither watched nor guarded, and not all of it committed.
    Partial,
    /// Neither, lazily bound pages (`crate::um::lazy`).
    Lazy,
    /// Neither, some of it in the card's memory (`crate::um::touches_card`).
    Card,
    /// Neither, plain committed memory.
    Plain,
}

const KINDS: [&str; 8] = [
    "watched", "guarded", "picked", "ahead", "partial", "lazy", "on card", "plain",
];

/// First fills by [`Kind`], and their bytes of title memory.
static FIRSTS: [[AtomicU64; 2]; 8] = [const { [const { AtomicU64::new(0) }; 2] }; 8];

/// A first fill of `bytes` bytes of title memory of kind `kind`.
pub(crate) fn first_fill(kind: Kind, bytes: usize) {
    FIRSTS[kind as usize][0].fetch_add(1, Relaxed);
    FIRSTS[kind as usize][1].fetch_add(bytes as u64, Relaxed);
}

/// Why the CPU reads a texture's memory or detiles it, set by the refresh
/// for what it does next ([`set_cause`]): what the line's counts of CPU
/// reads and detiles go by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cause {
    /// A first fill (of a host copy made or made again).
    First,
    /// A fill the card was to do and refused at the prelude.
    Fallback,
    /// The first check of a host copy filled without an asking of the write
    /// watch or the guards (picked by index, or ahead): the CPU reads it
    /// all and detiles it all.
    FirstLook,
    /// A write the write watch or the guards saw (or a version moved).
    Written,
    /// The guards' audit, every `AUDIT_FRAMES`.
    Audit,
    /// Partly mapped, read again every 30 frames.
    Partial,
    /// Memory neither watched nor guarded, hashed at every check.
    Untracked,
}

const CAUSES: [&str; 7] = [
    "first fill",
    "fallback",
    "first look",
    "written",
    "audit",
    "partial",
    "untracked",
];

thread_local! {
    static CAUSE: std::cell::Cell<Cause> = const { std::cell::Cell::new(Cause::First) };
}

/// What the CPU reads or detiles next on this thread is for `cause`.
pub(crate) fn set_cause(cause: Cause) {
    CAUSE.set(cause);
}

/// Bytes of title memory the CPU read, by [`Cause`]: reads and bytes; and
/// detiles on the CPU: textures and bytes of staging buffer written.
static READS: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];
static DETILES: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

/// The CPU read `bytes` bytes of a texture's memory, for this thread's
/// cause.
pub(crate) fn read_by_cpu(bytes: usize) {
    let cause = CAUSE.get() as usize;
    READS[cause][0].fetch_add(1, Relaxed);
    READS[cause][1].fetch_add(bytes as u64, Relaxed);
}

/// Checks of a texture after its fill answered with no byte read (the write
/// watch or the guards saw nothing, a texture picked by index is not checked
/// again, a partly mapped one waits its 30 frames, a probe is on its way),
/// and those answered by a probe of the card's.
static CHECKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A check answered with no byte read.
pub(crate) fn checked_quietly() {
    CHECKS[0].fetch_add(1, Relaxed);
}

/// A check answered by a probe of the card's ([`probe`]).
pub(crate) fn checked_by_probe() {
    CHECKS[1].fetch_add(1, Relaxed);
}

/// The fill about to be reserved refills a host copy that was filled before
/// (its memory was written since, or it was filled without an asking).
pub(crate) fn refill() {
    STATS[REFILLS].fetch_add(1, Relaxed);
}

/// A first fill of `bytes` bytes of title memory goes the CPU's way.
pub(crate) fn refused(why: Why, bytes: usize) {
    STATS[WHY_AT + why as usize].fetch_add(1, Relaxed);
    STATS[REFUSED_BYTES].fetch_add(bytes as u64, Relaxed);
    status();
}

/// The CPU detiled a texture (`textures`: 1, or 0 for one more part of it)
/// into `bytes` bytes of its staging buffer, for this thread's cause.
pub(crate) fn on_cpu(textures: u64, bytes: u64) {
    let cause = CAUSE.get() as usize;
    DETILES[cause][0].fetch_add(textures, Relaxed);
    DETILES[cause][1].fetch_add(bytes, Relaxed);
    if textures != 0 {
        status();
    }
}

/// What a check ([`verify_per_second`]) found.
pub(crate) enum Checked {
    Same,
    /// The memory was written since the fill's asking: not compared.
    Written,
    /// Differed, and the memory changed under the check (a second read on
    /// the CPU differs from the first, or a mapping of it changed since the
    /// fill): a race, not a fault of the detile.
    Raced,
    Differed,
    /// Differed, for a texture whose memory nothing tracks (picked by
    /// index), with no change of it seen: it may have been written since.
    DifferedUntracked,
}

/// `VICTORY_GPU_DETILE_AHEAD=0` (with the switch on): textures picked by
/// index that the card can fill are not filled ahead of the lists on our
/// threads (`texture::ahead`) but by the card in the list's prelude; they
/// may then show a frame later than ahead would have them.
pub(crate) fn ahead_to_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() && std::env::var_os("VICTORY_GPU_DETILE_AHEAD").is_some_and(|v| v == "0")
    })
}

/// Which way a fill on the card came: a list's prelude (a first fill), the
/// ahead threads' queue, a refill (after a write or a first look), or a
/// refill an audit's probe asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Path {
    List,
    Ahead,
    Refill,
    ProbeRefill,
}

/// What was known of a fill's memory when it was recorded, for the verify:
/// its way, whether lazily bound pages of it were shown to the card only
/// then (`um::lazy`), and how many of its pages were in the card's memory
/// (a different number when it lands: the residency moved some).
pub(crate) struct Note {
    pub(crate) path: Path,
    pub(crate) revealed: bool,
    pub(crate) card_pages: usize,
}

/// The texture's check of a fill read back: called with the ring's bytes of
/// it once the card has run the fill.
pub(crate) type Verify = Box<dyn FnOnce(&[u8], &Note) -> Checked + Send>;

// ---------------------------------------------------------------------------
// The ring's allocator (no D3D12), after skornuta's.

/// Granularity of the ring's slices: a copy's placement wants 512 bytes, a
/// root view 4; whole 64 KiB keeps the free list short.
pub(crate) const GRAIN: u64 = 64 << 10;

/// First-fit allocation of `size` bytes in grains (`GRAIN`, or another
/// power of two). A slice given back with a fence value is free once the
/// card has passed it ([`Arena::reclaim`]).
#[derive(Debug)]
pub(crate) struct Arena {
    size: u64,
    grain: u64,
    /// Free ranges: start, length; never touching (joined on release).
    free: BTreeMap<u64, u64>,
    /// Given back, waiting for the card: start, length, fence value.
    waiting: Vec<(u64, u64, u64)>,
    used: u64,
}

impl Arena {
    pub(crate) fn new(size: u64) -> Arena {
        Arena::with_grain(size, GRAIN)
    }

    pub(crate) fn with_grain(size: u64, grain: u64) -> Arena {
        debug_assert!(grain.is_power_of_two());
        let size = size / grain * grain;
        let mut free = BTreeMap::new();
        if size > 0 {
            free.insert(0, size);
        }
        Arena {
            size,
            grain,
            free,
            waiting: Vec::new(),
            used: 0,
        }
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// Bytes reserved or waiting for the card.
    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    /// The start of `len` bytes (rounded up to the grain), or `None` if no
    /// free range holds them now. Never waits.
    pub(crate) fn alloc(&mut self, len: u64) -> Option<u64> {
        let len = len.max(1).checked_next_multiple_of(self.grain)?;
        let (&at, &have) = self.free.iter().find(|&(_, &have)| have >= len)?;
        self.free.remove(&at);
        if have > len {
            self.free.insert(at + len, have - len);
        }
        self.used += len;
        Some(at)
    }

    /// Gives `[at, at + len)` back once the card has passed `fence` (0: now).
    pub(crate) fn release(&mut self, at: u64, len: u64, fence: u64) {
        let len = len.max(1).next_multiple_of(self.grain);
        if fence == 0 {
            self.insert_free(at, len);
        } else {
            self.waiting.push((at, len, fence));
        }
    }

    /// Frees what waits for fence values up to `completed`.
    pub(crate) fn reclaim(&mut self, completed: u64) {
        let mut i = 0;
        while i < self.waiting.len() {
            let (at, len, fence) = self.waiting[i];
            if fence <= completed {
                self.waiting.swap_remove(i);
                self.insert_free(at, len);
            } else {
                i += 1;
            }
        }
    }

    fn insert_free(&mut self, mut at: u64, mut len: u64) {
        debug_assert!(at + len <= self.size);
        self.used -= len;
        if let Some((&before, &blen)) = self.free.range(..at).next_back()
            && before + blen == at
        {
            self.free.remove(&before);
            at = before;
            len += blen;
        }
        if let Some(&alen) = self.free.get(&(at + len)) {
            self.free.remove(&(at + len));
            len += alen;
        }
        self.free.insert(at, len);
    }
}

// ---------------------------------------------------------------------------
// Tables as the shader reads them (no D3D12), after skornuta's.

/// The most bytes one run of a packed table copies: one thread's work.
const RUN_MOST: u64 = 64;

/// A table packed for the shader: `words` are the runs (tiled, linear,
/// bytes) and then the rows (tiled, xor, linear), three 32-bit words each;
/// `tiled_end` and `linear_end` bound every byte it reads and writes (slice
/// 0, no shift).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Packed {
    pub(crate) words: Vec<u32>,
    pub(crate) runs: u32,
    pub(crate) rows: u32,
    pub(crate) tiled_end: u64,
    pub(crate) linear_end: u64,
}

/// `table` packed for the shader, long runs cut into pieces of [`RUN_MOST`]
/// bytes where no row XORs bits into them; `Err` if it is not in whole
/// 32-bit words or does not fit 32-bit offsets.
pub(crate) fn pack(table: &CopyTable) -> Result<Packed, Why> {
    if !table.aligned(4) {
        return Err(Why::Unaligned);
    }
    let flips = table.rows.iter().any(|r| r.xor != 0);
    let mut runs: Vec<(u64, u64, u64)> = Vec::with_capacity(table.runs.len());
    for r in &table.runs {
        let (tiled, linear, len) = (r.tiled, u64::from(r.linear), u64::from(r.len));
        if flips || len <= RUN_MOST {
            runs.push((tiled, linear, len));
            continue;
        }
        let mut k = 0;
        while k < len {
            runs.push((tiled + k, linear + k, RUN_MOST.min(len - k)));
            k += RUN_MOST;
        }
    }
    let tiled_end = if flips {
        table
            .rows
            .iter()
            .flat_map(|row| {
                runs.iter()
                    .map(move |&(t, _, n)| row.tiled + (t ^ u64::from(row.xor)) + n)
            })
            .max()
            .unwrap_or(0)
    } else {
        table.rows.iter().map(|r| r.tiled).max().unwrap_or(0)
            + runs.iter().map(|&(t, _, n)| t + n).max().unwrap_or(0)
    };
    let small = |v: u64| u32::try_from(v).map_err(|_| Why::TooBig);
    small(tiled_end)?;
    small(table.linear_bytes)?;
    let mut words = Vec::with_capacity(3 * (runs.len() + table.rows.len()));
    for &(t, l, n) in &runs {
        words.extend([small(t)?, small(l)?, small(n)?]);
    }
    for r in &table.rows {
        words.extend([small(r.tiled)?, r.xor, small(r.linear)?]);
    }
    Ok(Packed {
        words,
        runs: runs.len() as u32,
        rows: table.rows.len() as u32,
        tiled_end,
        linear_end: table.linear_bytes,
    })
}

/// The slice whose table serves array slice `slice` of `layout`, and the
/// bytes the table is moved by for it: slice 0 and whole slices for a thin
/// layout without XOR (its rows differ by that alone), the slice itself
/// otherwise.
pub(crate) fn table_slice(layout: &Layout, slice: u32) -> (u32, u64) {
    if layout.desc.dimension != Dimension::Tex3d && !layout.thick && !layout.desc.swizzle.xor() {
        (0, u64::from(slice) * layout.slice_size)
    } else {
        (slice, 0)
    }
}

/// What the shader does with a packed table, on the CPU (tests): a word
/// outside `raw` or outside `out` from `out_at` to `out_end` is left out,
/// as on the card.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emulate(
    words: &[u32],
    runs: u32,
    rows: std::ops::Range<u32>,
    shift: u32,
    raw: &[u8],
    out: &mut [u8],
    out_at: u32,
    out_end: u32,
) {
    let w = |i: u32| words[i as usize];
    let rows_at = 3 * runs;
    for row in rows {
        for r in 0..runs {
            let (t, l, n) = (w(3 * r), w(3 * r + 1), w(3 * r + 2));
            let (rt, rx, rl) = (
                w(rows_at + 3 * row),
                w(rows_at + 3 * row + 1),
                w(rows_at + 3 * row + 2),
            );
            let src = rt + shift + (t ^ rx);
            let dst = out_at + rl + l;
            let mut k = 0;
            while k < n {
                let (s, d) = ((src + k) as usize, (dst + k) as usize);
                if s + 4 <= raw.len() && dst + k + 4 <= out_end && d + 4 <= out.len() {
                    out[d..d + 4].copy_from_slice(&raw[s..s + 4]);
                }
                k += 4;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The shader.

/// One dispatch copies by a table: a group's threads take runs (x) of one
/// row (y, from `row_first`); `shift` moves every tiled offset (an array
/// slice); `out_at` is the subresource's place in the ring's slice, which
/// no word is written past `out_end` of; `raw_len` bounds the reads.
///
/// Compiled at run time (`crate::host::compile`, `cs_5_1`) with the root
/// signature inside; relies on nothing but root constants, root SRVs and a
/// root UAV of raw buffers (`ByteAddressBuffer::Load`/`Load3`,
/// `RWByteAddressBuffer::Store`), integer arithmetic and a loop. After
/// skornuta's (victory-memory-stack patch 0003).
pub(crate) const SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Job : register(b0) {
    uint runs_at;
    uint run_count;
    uint rows_at;
    uint row_first;
    uint shift;
    uint out_at;
    uint raw_len;
    uint out_end;
};
ByteAddressBuffer raw : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= run_count) {
        return;
    }
    uint3 run = table.Load3((runs_at + id.x * 3) * 4);
    uint3 row = table.Load3((rows_at + (row_first + id.y) * 3) * 4);
    uint src = row.x + shift + (run.x ^ row.y);
    uint dst = out_at + row.z + run.y;
    for (uint k = 0; k < run.z; k += 4) {
        if (src + k + 4 <= raw_len && dst + k + 4 <= out_end) {
            outb.Store(dst + k, raw.Load(src + k));
        }
    }
}
"#;

/// Most groups along one axis of a dispatch.
const GROUPS_MOST: u32 = 65_535;

/// A probe: a hash of every KiB of memory, one 64-bit word each
/// ([`chunk_hashes`] is the same on the CPU). One thread a KiB; the words
/// past `len` count as zeros and are not read.
pub(crate) const PROBE_SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
cbuffer Probe : register(b0) {
    uint len;
    uint out_at;
    uint chunk_first;
    uint chunks;
};
ByteAddressBuffer raw : register(t0);
RWByteAddressBuffer outb : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= chunks) {
        return;
    }
    uint c = chunk_first + id.x;
    uint a = 0x811c9dc5u;
    uint b = 0x9e3779b9u ^ c;
    for (uint i = 0; i < 256u; i++) {
        uint at = c * 1024u + i * 4u;
        uint w = 0u;
        [branch] if (at + 4u <= len) {
            w = raw.Load(at);
        }
        a = (a ^ w) * 0x01000193u;
        b = (b ^ w) * 0x85ebca6bu;
        b = b ^ (b >> 13);
    }
    outb.Store2(out_at + id.x * 8u, uint2(a, b));
}
"#;

/// Bytes of memory a probe word covers.
pub(crate) const CHUNK: usize = 1024;

/// What [`PROBE_SHADER`] makes of `bytes`, on the CPU: a word for every KiB
/// (the last one's missing words as zeros).
pub(crate) fn chunk_hashes(bytes: &[u8]) -> Vec<u64> {
    let len = bytes.len();
    (0..len.div_ceil(CHUNK))
        .map(|c| {
            let mut a: u32 = 0x811c_9dc5;
            let mut b: u32 = 0x9e37_79b9 ^ c as u32;
            for i in 0..256 {
                let at = c * CHUNK + i * 4;
                let w = bytes
                    .get(at..at + 4)
                    .map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
                a = (a ^ w).wrapping_mul(0x0100_0193);
                b = (b ^ w).wrapping_mul(0x85eb_ca6b);
                b ^= b >> 13;
            }
            u64::from(a) | u64::from(b) << 32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The rings, the tables, the probes, and the work of a prelude.

/// A table in the table buffer: where its words start, and its bounds.
#[derive(Debug, Clone, Copy)]
struct Table {
    at: u32,
    runs: u32,
    rows: u32,
    tiled_end: u64,
    linear_end: u64,
}

/// One dispatch.
struct Job {
    constants: [u32; 8],
    raw: u64,
    out: u64,
    groups: (u32, u32),
}

/// A fill read back for a check, waiting for the card.
struct Check {
    back: ID3D12Resource,
    at: u64,
    len: u64,
    verify: Verify,
    note: Note,
    fence: u64,
}

// SAFETY: a D3D12 object (free-threaded) and a check the texture made to be
// sent.
unsafe impl Send for Check {}

/// A ring in the card's memory the detile writes and copies read: the
/// lists' (the host queue's), or the ahead threads' (their compute queue's).
struct Ring {
    buffer: ID3D12Resource,
    gpu: u64,
    arena: Arena,
}

/// Where probes write: CPU-visible memory the card writes (the host's shared
/// buffers), its mapping, address, and allocator.
struct Probes {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    arena: Arena,
}

struct State {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// The probe's, if it could be made.
    probe: Option<(ID3D12RootSignature, ID3D12PipelineState, Probes)>,
    ring: Ring,
    /// The ahead threads' ring, made at their first ask.
    ahead: Option<Ring>,
    /// The table buffer: resource, mapping, address, bytes, bytes used.
    tables: (ID3D12Resource, usize, u64, u64, u64),
    cache: HashMap<Key, Result<Table, Why>>,
    /// Checks sent, waiting for their fence.
    checks: Vec<Check>,
    /// Probes sent, waiting for their fence: the probe, where it wrote, the
    /// fence value.
    probes: Vec<(Arc<Probe>, u64, u64)>,
    /// When a check was last taken (seconds), and how many in that second.
    checked: (u64, u64),
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used under
// `STATE`'s lock.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A table's identity: the layout, mip and slice it is made for, and the
/// pitches.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    layout: [u32; 11],
    mip: u32,
    slice: u32,
    row_pitch: u64,
    depth_pitch: u64,
}

fn key(layout: &Layout, mip: u32, slice: u32, row_pitch: u64, depth_pitch: u64) -> Key {
    let d = &layout.desc;
    let dimension = match d.dimension {
        Dimension::Tex1d => 1,
        Dimension::Tex2d => 2,
        Dimension::Tex3d => 3,
    };
    Key {
        layout: [
            dimension,
            d.width,
            d.height,
            d.depth,
            d.mips,
            d.element_bytes,
            d.block,
            d.samples,
            d.swizzle.0,
            layout.pipes.pipes_log2 << 8 | layout.pipes.packers_log2,
            layout.pipe_bank_xor,
        ],
        mip,
        slice,
        row_pitch,
        depth_pitch,
    }
}

/// Whether the ring and the shader are there (made at the first ask, once).
fn ready() -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        if !on() {
            return false;
        }
        match make() {
            Ok(state) => {
                tracing::info!(
                    ring_mb = state.ring.arena.size() >> 20,
                    table_mb = state.tables.3 >> 20,
                    probes = state.probe.is_some(),
                    verify = verify_per_second(),
                    "VICTORY_GPU_DETILE=1: title textures are detiled on the card"
                );
                *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_GPU_DETILE=1: no detile on the card (textures are detiled on the CPU)");
                false
            }
        }
    })
}

/// A compute shader of ours (its root signature inside) and its pipeline.
fn pipeline(source: &str) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
    let code = crate::host::compile(
        source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )?;
    // SAFETY: the blob's bytes; the root signature is inside the shader.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState =
            host.device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
        Ok((root, pso))
    }
}

/// A ring of `size` bytes in the card's memory (`VICTORY_GPU_DETILE_*_MB`):
/// only with room under 85 % of the budget after it, halved down to 32 MB to
/// find it.
fn make_ring(mut size: u64, what: &'static str) -> Option<Ring> {
    let host = crate::host::host()?;
    let buffer = loop {
        let room = host
            .video_memory()
            .is_none_or(|[budget, used, ..]| used + size <= budget / 100 * 85);
        if room && let Some(buffer) = host.uav_buffer(size) {
            break buffer;
        }
        size /= 2;
        if size < 32 << 20 {
            tracing::warn!(
                what,
                "VICTORY_GPU_DETILE=1: no room in the card's budget for a detile ring"
            );
            return None;
        }
    };
    crate::host::name(&buffer, || format!("detile: {what}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Ring {
        buffer,
        gpu,
        arena: Arena::new(size),
    })
}

fn make() -> windows::core::Result<State> {
    let empty = windows::core::Error::empty;
    let host = crate::host::host().ok_or_else(empty)?;
    let (root, pso) = pipeline(SHADER)?;
    // Peak demand of a submission's fills is the ring's measure (the line
    // says it); 128 MB fell short in loading bursts.
    let ring = make_ring(
        mb("VICTORY_GPU_DETILE_RING_MB", 256, 32, 1024),
        "the lists' ring",
    )
    .ok_or_else(empty)?;
    let table_size = mb("VICTORY_GPU_DETILE_TABLE_MB", 32, 4, 256);
    let (tables, table_data) = host.upload_buffer(table_size).ok_or_else(empty)?;
    crate::host::name(&tables, || "detile: tables".into());
    // The probe: without it guarded textures keep the CPU's audit.
    let probe_size = mb("VICTORY_GPU_DETILE_PROBE_MB", 8, 1, 256);
    let probe = match pipeline(PROBE_SHADER) {
        Ok((root, pso)) => host.shared_buffer(probe_size).map(|(buffer, data)| {
            crate::host::name(&buffer, || "detile: probes".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (
                root,
                pso,
                Probes {
                    _buffer: buffer,
                    data: data as usize,
                    gpu,
                    arena: Arena::with_grain(probe_size, 256),
                },
            )
        }),
        Err(e) => {
            tracing::warn!(error = %e, "VICTORY_GPU_DETILE=1: no probe shader (guarded textures are audited on the CPU)");
            None
        }
    };
    // SAFETY: a live buffer.
    let table_gpu = unsafe { tables.GetGPUVirtualAddress() };
    Ok(State {
        root,
        pso,
        probe,
        ring,
        ahead: None,
        tables: (tables, table_data as usize, table_gpu, table_size, 0),
        cache: HashMap::new(),
        checks: Vec::new(),
        probes: Vec::new(),
        checked: (0, 0),
    })
}

/// Whether a fill of `layout` from `[start, start + len)` can go to the
/// card, as far as can be told before it is recorded: its shape, and its
/// memory wholly in a mirror and shown to the card (which this asks to show
/// it, as a draw that reads it would).
pub(crate) fn eligible(layout: &Layout, start: usize, len: usize) -> Result<(), Why> {
    shape(layout)?;
    readable(start, len).map(|_| ())
}

/// The card's address of `[start, start + len)` in the mirror, if every page
/// of it holds a mapping of ours the card is shown, and whether some lazily
/// bound page of it was shown to the card only now (by this asking: the
/// driver maps it at the next submission).
fn readable(start: usize, len: usize) -> Result<(u64, bool), Why> {
    let before = crate::um::lazy::all_seen(start, len);
    let raw = crate::um::gpu_at_cold(start as u64, len as u64).ok_or(Why::NotMirrored)?;
    if !crate::um::holds(start, len) {
        return Err(Why::NotShown);
    }
    if !crate::um::lazy::all_seen(start, len) {
        return Err(Why::Hidden);
    }
    Ok((raw, !before))
}

fn shape(layout: &Layout) -> Result<(), Why> {
    let d = &layout.desc;
    // Thin and thick 3D, 1D and 2D, arrays: the table holds every depth
    // slice's rows (`Layout::copy_table`).
    if d.samples != 1 || d.swizzle.xor() {
        return Err(Why::Shape);
    }
    if d.element_bytes < 4 {
        return Err(Why::Narrow);
    }
    Ok(())
}

/// One subresource of a fill, as the staging state lays it out.
pub(crate) struct Sub {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    /// Footprint offset and row pitch, rows, depth, and width in texels.
    pub(crate) offset: u64,
    pub(crate) row_pitch: u64,
    pub(crate) rows: u32,
    pub(crate) depth: u32,
    pub(crate) width: u32,
}

/// Whether the copy of `sub`'s footprint reads exactly what the detile of
/// its mip writes: as many elements a row, rows and depth slices. (Where
/// the footprint is larger the copy reads ring bytes no fill wrote, which
/// another fill left there.)
pub(crate) fn footprint_fits(layout: &Layout, sub: &Sub) -> bool {
    layout.mips.get(sub.mip as usize).is_some_and(|m| {
        sub.width.div_ceil(layout.desc.block.max(1)) == m.width
            && sub.rows == m.height
            && sub.depth == m.depth
    })
}

/// What a prelude (or an ahead thread's list) detiles: its dispatches, the
/// ring slices they write and the checks it reads back.
#[derive(Default)]
pub(crate) struct Work {
    jobs: Vec<Job>,
    slices: Vec<(u64, u64)>,
    checks: Vec<(u64, u64, Verify, Note)>,
    /// Probes that go ahead of the fills (confirmations): the probe, the
    /// memory's address on the card, where its words go, how many.
    probes: Vec<(Arc<Probe>, u64, u64, u64)>,
}

/// The slices, checks and probes of a recorded list, held until it is sent
/// and given its fence value ([`sent`]).
pub(crate) struct Held {
    slices: Vec<(u64, u64)>,
    checks: Vec<Check>,
    probes: Vec<(Arc<Probe>, u64)>,
    /// Whether the list's copies read the ring (then [`record_after`]).
    ring: bool,
}

impl Held {
    pub(crate) fn uses_ring(&self) -> bool {
        self.ring
    }
}

impl Work {
    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }
}

impl State {
    /// A probe of `[start, start + len)` at `raw` recorded with `work`, ahead
    /// of its fills: room for its words now, or `None`.
    fn fill_probe(
        &mut self,
        work: &mut Work,
        start: usize,
        len: usize,
        raw: u64,
    ) -> Option<Arc<Probe>> {
        let (_, _, out) = self.probe.as_mut()?;
        let words = len.div_ceil(CHUNK) as u64;
        let at = out.arena.alloc(8 * words)?;
        let p = Arc::new(Probe {
            start,
            len,
            asked: 0,
            state: AtomicU8::new(0),
            words: Mutex::new(Vec::new()),
        });
        work.probes.push((p.clone(), raw, at, words));
        Some(p)
    }
}

impl State {
    /// The table for a subresource and the shift that moves it to its
    /// slice: from the cache, or made, checked and put in the table buffer.
    fn table(&mut self, layout: &Layout, sub: &Sub) -> Result<(Table, u64), Why> {
        let (slice, shift) = table_slice(layout, sub.slice);
        let depth_pitch = sub.row_pitch * u64::from(sub.rows);
        let key = key(layout, sub.mip, slice, sub.row_pitch, depth_pitch);
        if let Some(found) = self.cache.get(&key) {
            return found.map(|t| (t, shift));
        }
        let made = layout
            .copy_table(sub.mip, slice, sub.row_pitch as usize, depth_pitch as usize)
            .map_err(|_| Why::NoTable)
            .and_then(|t| pack(&t));
        let packed = match made {
            Ok(packed) => packed,
            Err(why) => {
                // What the layout is does not change: asked once.
                self.cache.insert(key, Err(why));
                return Err(why);
            }
        };
        let bytes = 4 * packed.words.len() as u64;
        let at = self.tables.4.next_multiple_of(16);
        if at + bytes > self.tables.3 || at / 4 > u64::from(u32::MAX) {
            // Not cached: asked again (and refused again: the buffer only
            // fills).
            return Err(Why::Tables);
        }
        // SAFETY: inside the table buffer's mapping (checked above); the
        // card reads only tables written before the lists that use them
        // were sent, and a table is never written again.
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed.words.as_ptr().cast::<u8>(),
                (self.tables.1 as *mut u8).add(at as usize),
                bytes as usize,
            );
        }
        self.tables.4 = at + bytes;
        let table = Table {
            at: (at / 4) as u32,
            runs: packed.runs,
            rows: packed.rows,
            tiled_end: packed.tiled_end,
            linear_end: packed.linear_end,
        };
        self.cache.insert(key, Ok(table));
        Ok((table, shift))
    }

    /// The parts of a fill's tables, each checked against the memory and its
    /// part of the output.
    fn parts(
        &mut self,
        layout: &Layout,
        subs: &[Sub],
        read: usize,
        out_len: u64,
    ) -> Result<Vec<(u64, u64, Table, u32)>, Why> {
        let mut parts = Vec::with_capacity(subs.len());
        for sub in subs {
            if !footprint_fits(layout, sub) {
                return Err(Why::Footprint);
            }
            let (table, shift) = self.table(layout, sub)?;
            let bytes = part_bytes(sub, out_len);
            if shift + table.tiled_end > read as u64 || table.linear_end > bytes {
                return Err(Why::Bounds);
            }
            parts.push((sub.offset, bytes, table, shift as u32));
        }
        Ok(parts)
    }
}

/// The bytes of a subresource's part of the output: whole rows of the pitch,
/// but the last subresource's last row ends at the footprints' total.
pub(crate) fn part_bytes(sub: &Sub, out_len: u64) -> u64 {
    let whole = sub.row_pitch * u64::from(sub.rows) * u64::from(sub.depth);
    whole.min(out_len.saturating_sub(sub.offset))
}

/// The dispatches of a fill's `parts` from `raw` (title memory, `read`
/// bytes) into the ring slice at `out`.
fn jobs(work: &mut Work, parts: Vec<(u64, u64, Table, u32)>, raw: u64, read: usize, out: u64) {
    for (offset, bytes, t, shift) in parts {
        let mut first = 0;
        while first < t.rows {
            let rows = (t.rows - first).min(GROUPS_MOST);
            work.jobs.push(Job {
                constants: [
                    t.at,
                    t.runs,
                    t.at + 3 * t.runs,
                    first,
                    shift,
                    offset as u32,
                    read as u32,
                    (offset + bytes) as u32,
                ],
                raw,
                out,
                groups: (t.runs.div_ceil(64), rows),
            });
            first += rows;
        }
    }
}

/// At the prelude that uploads it: the dispatches that detile a fill of
/// `layout` from title memory `[start, start + read)` into a slice of the
/// lists' ring of `out_len` bytes laid out as `subs`, added to `work`, and
/// the slice's start in [`ring`]; or why it goes the CPU's way (nothing
/// reserved then). The memory must still be in the mirror and shown to the
/// card. Never waits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reserve(
    work: &mut Work,
    layout: &Layout,
    subs: &[Sub],
    start: usize,
    read: usize,
    out_len: u64,
    path: Path,
    verify: Option<Verify>,
    confirmed: bool,
) -> Result<u64, Why> {
    let (raw, revealed, completed) = before_reserve(layout, start, read, out_len)?;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.as_mut().ok_or(Why::NotReady)?;
    if out_len > state.ring.arena.size() {
        return Err(Why::TooBig);
    }
    let parts = state.parts(layout, subs, read, out_len)?;
    state.ring.arena.reclaim(completed);
    let at = state.ring.arena.alloc(out_len).ok_or(Why::Full)?;
    STATS[PEAK].fetch_max(state.ring.arena.used(), Relaxed);
    let out = state.ring.gpu + at;
    jobs(work, parts, raw, read, out);
    work.slices.push((at, out_len));
    if confirmed {
        confirm_fill(state, work, start, read, raw);
    }
    if let Some(verify) = verify {
        let note = Note {
            path,
            revealed,
            card_pages: crate::um::card_pages_in(start, read),
        };
        work.checks.push((at, out_len, verify, note));
    }
    STATS[CARD].fetch_add(1, Relaxed);
    STATS[CARD_BYTES].fetch_add(read as u64, Relaxed);
    drop(guard);
    status();
    Ok(at)
}

/// What every reservation checks first: the shape, the switch, the
/// shader's offsets, the memory readable by the card; and lands what the
/// card has run. The memory's address on the card, and the fence value the
/// card has passed.
fn before_reserve(
    layout: &Layout,
    start: usize,
    read: usize,
    out_len: u64,
) -> Result<(u64, bool, u64), Why> {
    shape(layout)?;
    if !ready() {
        return Err(Why::NotReady);
    }
    // Every offset the shader adds stays below 2^32.
    let small = |v: u64| v < u64::from(u32::MAX) - 2 * RUN_MOST;
    if !small(read as u64) || !small(out_len) {
        return Err(Why::TooBig);
    }
    let (raw, revealed) = readable(start, read)?;
    poll();
    Ok((
        raw,
        revealed,
        crate::host::host().map_or(0, |h| h.completed()),
    ))
}

/// The ring the lists' fills are in: the source of the prelude's copies.
pub(crate) fn ring() -> Option<ID3D12Resource> {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|s| s.ring.buffer.clone())
}

/// Whether a fill (or a probe) now is to be read back and compared.
pub(crate) fn check_due() -> bool {
    let most = verify_per_second();
    if most == 0 {
        return false;
    }
    if most == u64::MAX {
        return true;
    }
    let now = crate::host::now_ms() / 1000;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return false;
    };
    if state.checked.0 != now {
        state.checked = (now, 0);
    }
    if state.checked.1 >= most {
        return false;
    }
    state.checked.1 += 1;
    true
}

// ---------------------------------------------------------------------------
// Probes.

/// A probe of `[start, start + len)` asked for ([`probe`]): waiting to be
/// recorded and run, landed with its words ([`chunk_hashes`]), or failed
/// (the memory was not readable by the card when recorded, or no probe).
pub(crate) struct Probe {
    start: usize,
    len: usize,
    /// The guards' asking it was asked for after (0: none), for the verify.
    asked: u64,
    /// 0 waiting, 1 landed, 2 failed.
    state: AtomicU8,
    words: Mutex<Vec<u64>>,
}

/// What a probe came to.
pub(crate) enum Probed {
    Waiting,
    Failed,
    Landed(Vec<u64>),
}

impl Probe {
    pub(crate) fn outcome(&self) -> Probed {
        match self.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => Probed::Waiting,
            1 => Probed::Landed(std::mem::take(
                &mut *self.words.lock().unwrap_or_else(|e| e.into_inner()),
            )),
            _ => Probed::Failed,
        }
    }

    fn fail(&self) {
        self.state.store(2, std::sync::atomic::Ordering::Release);
    }

    fn land(&self, words: Vec<u64>) {
        *self.words.lock().unwrap_or_else(|e| e.into_inner()) = words;
        self.state.store(1, std::sync::atomic::Ordering::Release);
    }
}

/// Probes asked for, waiting for a list to record them.
static ASKED: Mutex<Vec<Arc<Probe>>> = Mutex::new(Vec::new());
static ASKED_N: AtomicU64 = AtomicU64::new(0);

/// Whether the probe can be had at all (its shader and buffer made).
pub(crate) fn probes_ready() -> bool {
    ready()
        && STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.probe.is_some())
}

/// Asks for a probe of `[start, start + len)`: recorded by the next list's
/// prelude on the host queue ahead of the fills that prelude records, so a
/// probe asked for before a fill of the same memory in the same submission
/// runs before that fill reads it.
pub(crate) fn probe(start: usize, len: usize, asked: u64) -> Arc<Probe> {
    let p = Arc::new(Probe {
        start,
        len,
        asked,
        state: AtomicU8::new(0),
        words: Mutex::new(Vec::new()),
    });
    if !probes_ready() || len == 0 || len as u64 >= u64::from(u32::MAX) - 2 * CHUNK as u64 {
        p.fail();
        return p;
    }
    ASKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(p.clone());
    ASKED_N.fetch_add(1, Relaxed);
    p
}

/// Whether probes wait for a prelude to record them.
pub(crate) fn probes_waiting() -> bool {
    ASKED_N.load(Relaxed) != 0
}

/// Records `work`'s detiles (and the probes asked for) into a prelude, ahead
/// of its copies: a barrier that has every earlier write of the card's to
/// title memory done before the reads, the probes, the ring COMMON ->
/// UNORDERED_ACCESS, the dispatches, the ring UNORDERED_ACCESS ->
/// COPY_SOURCE, and the checks' read-backs. The copies follow, then
/// [`record_after`] if [`Held::uses_ring`]. Returns what the prelude holds
/// until it is sent ([`sent`]).
pub(crate) fn record(list: &ID3D12GraphicsCommandList, work: Work) -> Option<Held> {
    poll();
    let asked: Vec<Arc<Probe>> = if probes_waiting() {
        ASKED_N.store(0, Relaxed);
        std::mem::take(&mut *ASKED.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        Vec::new()
    };
    if work.jobs.is_empty() && asked.is_empty() {
        return None;
    }
    let host = crate::host::host()?;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.as_mut()?;
    let completed = host.completed();
    // The probes: each the memory readable by the card now, and room for
    // its words (else failed, or asked again by the next prelude); the
    // fills' own first.
    let mut probes = work.probes;
    let mut again = Vec::new();
    if let Some((_, _, out)) = &mut state.probe {
        out.arena.reclaim(completed);
        for p in asked {
            let Ok((raw, _)) = readable(p.start, p.len) else {
                p.fail();
                continue;
            };
            let words = p.len.div_ceil(CHUNK) as u64;
            match out.arena.alloc(8 * words) {
                Some(at) => probes.push((p, raw, at, words)),
                None => again.push(p),
            }
        }
    } else {
        asked.iter().for_each(|p| p.fail());
    }
    if !again.is_empty() {
        ASKED_N.fetch_add(again.len() as u64, Relaxed);
        ASKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(again);
    }
    let (common, uav, source) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let checks = read_backs(host, work.checks);
    // SAFETY: an open list; the rings, the probe buffer and the table buffer
    // live for the run, title memory's mirrors too; every job's offsets were
    // checked against its memory and its slice when it was reserved, and
    // again in the shader; every probe's against its memory now.
    unsafe {
        // Whatever the card wrote to title memory before (a UAV write, a
        // copy) is done and visible to the reads.
        list.ResourceBarrier(&[crate::indirect::uav_barrier(), everything_barrier()]);
        record_probes(list, state, &probes);
        if !work.jobs.is_empty() {
            list.ResourceBarrier(&[crate::host::transition(&state.ring.buffer, common, uav)]);
            dispatch(list, state, &work.jobs);
            list.ResourceBarrier(&[crate::host::transition(&state.ring.buffer, uav, source)]);
            for check in &checks {
                list.CopyBufferRegion(&check.back, 0, &state.ring.buffer, check.at, check.len);
            }
        }
    }
    STATS[DISPATCHES].fetch_add(work.jobs.len() as u64, Relaxed);
    Some(Held {
        ring: !work.jobs.is_empty(),
        slices: work.slices,
        checks,
        probes: probes.into_iter().map(|(p, _, at, _)| (p, at)).collect(),
    })
}

/// Records `probes` (ahead of fills that read the same memory).
///
/// # Safety
/// An open list; every probe's memory checked readable by the card when it
/// was taken.
unsafe fn record_probes(
    list: &ID3D12GraphicsCommandList,
    state: &State,
    probes: &[(Arc<Probe>, u64, u64, u64)],
) {
    let Some((root, pso, out)) = &state.probe else {
        return;
    };
    if probes.is_empty() {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        for (p, raw, at, words) in probes {
            let mut first = 0u64;
            while first < *words {
                let n = (*words - first).min(u64::from(GROUPS_MOST) * 64);
                let c = [p.len as u32, 0, first as u32, n as u32];
                list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, *raw);
                list.SetComputeRootUnorderedAccessView(2, out.gpu + at + 8 * first);
                list.Dispatch(n.div_ceil(64) as u32, 1, 1);
                first += n;
            }
            STATS[PROBES].fetch_add(1, Relaxed);
            STATS[PROBE_BYTES].fetch_add(p.len as u64, Relaxed);
        }
        // The probes read what the fills after them read: before them.
        list.ResourceBarrier(&[crate::indirect::uav_barrier()]);
    }
}

/// An aliasing barrier of no resource: every earlier write of the card's
/// (copies too, not only unordered access) is done before what follows.
fn everything_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// The read-back buffers of `checks`.
fn read_backs(host: &crate::host::Host, checks: Vec<(u64, u64, Verify, Note)>) -> Vec<Check> {
    checks
        .into_iter()
        .filter_map(|(at, len, verify, note)| {
            Some(Check {
                back: host.read_back_buffer(len)?,
                at,
                len,
                verify,
                note,
                fence: u64::MAX,
            })
        })
        .collect()
}

/// The detile's dispatches.
///
/// # Safety
/// An open list; every job checked when it was reserved.
unsafe fn dispatch(list: &ID3D12GraphicsCommandList, state: &State, jobs: &[Job]) {
    // SAFETY: the caller's.
    unsafe {
        list.SetComputeRootSignature(&state.root);
        list.SetPipelineState(&state.pso);
        list.SetComputeRootShaderResourceView(2, state.tables.2);
        for job in jobs {
            list.SetComputeRoot32BitConstants(0, 8, job.constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, job.raw);
            list.SetComputeRootUnorderedAccessView(3, job.out);
            list.Dispatch(job.groups.0, job.groups.1, 1);
        }
    }
}

/// After the prelude's copies from the ring: the ring back to the common
/// state, where it rests between preludes.
pub(crate) fn record_after(list: &ID3D12GraphicsCommandList) {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref() else {
        return;
    };
    // SAFETY: an open list; the ring lives for the run.
    unsafe {
        list.ResourceBarrier(&[crate::host::transition(
            &state.ring.buffer,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
}

/// A prelude that detiled or probed was sent with fence value `fence`: its
/// slices go back once the card has passed it, its checks are compared and
/// its probes landed then.
pub(crate) fn sent(held: Held, fence: u64) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return;
    };
    for (at, len) in held.slices {
        state.ring.arena.release(at, len, fence);
    }
    state
        .checks
        .extend(held.checks.into_iter().map(|c| Check { fence, ..c }));
    state
        .probes
        .extend(held.probes.into_iter().map(|(p, at)| (p, at, fence)));
}

/// Lands what the card has run: probes (their words read from the probe
/// buffer, their room given back) and checks (compared outside the lock: a
/// check asks the write watch and reads title memory). Never waits for the
/// lock: another thread landing does it.
pub(crate) fn poll() {
    let completed = crate::host::host().map_or(0, |h| h.completed());
    let (checks, probes) = {
        let Ok(mut guard) = STATE.try_lock() else {
            return;
        };
        let Some(state) = guard.as_mut() else {
            return;
        };
        let mut checks = Vec::new();
        let mut i = 0;
        while i < state.checks.len() {
            if state.checks[i].fence <= completed {
                checks.push(state.checks.swap_remove(i));
            } else {
                i += 1;
            }
        }
        let mut probes = Vec::new();
        let mut i = 0;
        while i < state.probes.len() {
            if state.probes[i].2 <= completed {
                let (p, at, _) = state.probes.swap_remove(i);
                let words = p.len.div_ceil(CHUNK);
                if let Some((_, _, out)) = &mut state.probe {
                    // SAFETY: the probe's words in the probe buffer's mapping,
                    // written by a list the card has run, before their room
                    // is given back.
                    let got = unsafe {
                        std::slice::from_raw_parts(
                            (out.data as *const u8).add(at as usize),
                            8 * words,
                        )
                    };
                    let words: Vec<u64> = got
                        .chunks_exact(8)
                        .map(|w| u64::from_le_bytes(w.try_into().unwrap_or([0; 8])))
                        .collect();
                    out.arena.release(at, 8 * words.len() as u64, 0);
                    probes.push((p, words));
                }
            } else {
                i += 1;
            }
        }
        (checks, probes)
    };
    for (p, words) in probes {
        if check_due() {
            verify_probe(&p, &words);
        }
        p.land(words);
    }
    land(checks);
    confirmations();
}

/// A confirmation of a fill of a texture picked by index ([`confirm`]): its
/// memory, the probe that went ahead of the fill, the second one (or its
/// words once the first landed).
struct Confirmation {
    start: usize,
    len: usize,
    first: Arc<Probe>,
    words: Option<Vec<u64>>,
    second: Option<Arc<Probe>>,
}

/// Confirmations on their way.
static CONFIRMING: Mutex<Vec<Confirmation>> = Mutex::new(Vec::new());

/// The most confirmations on their way: past them fills go unconfirmed.
const CONFIRMING_MOST: usize = 1 << 16;

/// Has the fill whose dispatches were just added to `work` confirmed: a
/// probe of its memory recorded ahead of it in the same list.
fn confirm_fill(state: &mut State, work: &mut Work, start: usize, len: usize, raw: u64) {
    if confirm() == Confirm::Off {
        return;
    }
    let mut confirming = CONFIRMING.lock().unwrap_or_else(|e| e.into_inner());
    if confirming.len() >= CONFIRMING_MOST {
        CONFIRMS[2].fetch_add(1, Relaxed);
        return;
    }
    let Some(first) = state.fill_probe(work, start, len, raw) else {
        CONFIRMS[2].fetch_add(1, Relaxed);
        return;
    };
    confirming.push(Confirmation {
        start,
        len,
        first,
        words: None,
        second: None,
    });
}

/// Moves confirmations on: the first probe landed asks for the second (or,
/// `cpu`, is compared with the CPU's hash of the memory, read twice to tell
/// a change under the check); both landed are compared. A difference has the
/// slots of the texture there looked at again (`descriptor::host::remapped`),
/// which fills it anew. Never waits for the lock.
fn confirmations() {
    let Ok(mut confirming) = CONFIRMING.try_lock() else {
        return;
    };
    let mut redo = Vec::new();
    // Second probes are asked for after this lock is let go: `probe` takes the
    // state's lock, and `reserve_ahead` holds that one while it waits for this
    // (`confirm_fill`). Asked under this lock, the two ahead threads waited for
    // each other for good: no frame began, and the title's hang handler ended
    // the run (seen 2026-12-01, twice, entering the world from the menu).
    let mut second = Vec::new();
    confirming.retain_mut(|c| {
        if c.words.is_none() {
            match c.first.outcome() {
                Probed::Waiting => return true,
                Probed::Failed => {
                    CONFIRMS[2].fetch_add(1, Relaxed);
                    return false;
                }
                Probed::Landed(words) => {
                    if confirm() == Confirm::Cpu {
                        let read = || {
                            let mut bytes = vec![0u8; c.len];
                            crate::host::copy_mapped(
                                bytes.as_mut_ptr(),
                                c.start as *const u8,
                                c.len,
                                false,
                            );
                            bytes
                        };
                        let first = read();
                        let same = chunk_hashes(&first) == words;
                        if !same && read() == first {
                            tracing::warn!(
                                memory = format_args!("{:#x}", c.start),
                                len = c.len,
                                "VICTORY_GPU_DETILE_CONFIRM=cpu: the card read other bytes than the CPU reads (stable): filled again"
                            );
                        }
                        CONFIRMS[usize::from(!same)].fetch_add(1, Relaxed);
                        if !same {
                            redo.push((c.start, c.len));
                        }
                        return false;
                    }
                    c.words = Some(words);
                    second.push((c.start, c.len));
                    return true;
                }
            }
        }
        // (Its second probe is asked for below, once the lock is let go.)
        let Some(again) = &c.second else {
            return true;
        };
        match again.outcome() {
            Probed::Waiting => true,
            Probed::Failed => {
                CONFIRMS[2].fetch_add(1, Relaxed);
                false
            }
            Probed::Landed(words) => {
                let same = c.words.as_ref() == Some(&words);
                CONFIRMS[usize::from(!same)].fetch_add(1, Relaxed);
                if !same {
                    redo.push((c.start, c.len));
                }
                false
            }
        }
    });
    drop(confirming);
    if !second.is_empty() {
        let asked: Vec<(usize, usize, Arc<Probe>)> = second
            .into_iter()
            .map(|(start, len)| (start, len, probe(start, len, 0)))
            .collect();
        let mut confirming = CONFIRMING.lock().unwrap_or_else(|e| e.into_inner());
        for (start, len, again) in asked {
            if let Some(c) = confirming.iter_mut().find(|c| {
                c.start == start && c.len == len && c.words.is_some() && c.second.is_none()
            }) {
                c.second = Some(again);
            }
        }
    }
    for (start, len) in redo {
        crate::descriptor::host::remapped(start, len);
    }
}

/// `VICTORY_GPU_DETILE_VERIFY`: a probe's words against the CPU's hash of the
/// memory read now, where the guards saw no write since the asking it was
/// asked after (and read again, to tell a change under the check).
fn verify_probe(p: &Probe, words: &[u64]) {
    if p.asked == 0
        || crate::watch::writes(p.start, p.start + p.len, true)
            .is_none_or(|(_, written)| written.iter().any(|&(_, w)| w > p.asked))
    {
        return;
    }
    let read = || {
        let mut bytes = vec![0u8; p.len];
        crate::host::copy_mapped(bytes.as_mut_ptr(), p.start as *const u8, p.len, false);
        bytes
    };
    let first = read();
    let cpu = chunk_hashes(&first);
    STATS[PROBES_CHECKED].fetch_add(1, Relaxed);
    let Some(at) = cpu.iter().zip(words).position(|(a, b)| a != b) else {
        return;
    };
    if read() != first {
        STATS[PROBES_RACED].fetch_add(1, Relaxed);
        return;
    }
    let n = STATS[PROBES_DIFFERED].fetch_add(1, Relaxed);
    if n < 32 {
        tracing::error!(
            memory = format_args!("{:#x}", p.start),
            len = p.len,
            chunk = at,
            card = format_args!("{:#018x}", words[at]),
            cpu = format_args!("{:#018x}", cpu[at]),
            "VICTORY_GPU_DETILE_VERIFY: the card's probe differs from the CPU's hash of the same memory"
        );
    }
}

/// Compares checks that landed.
fn land(landed: Vec<Check>) {
    for check in landed {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of `len` bytes a list that has run
        // wrote; mapped for reading and let go.
        let got = unsafe {
            if check.back.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                continue;
            }
            std::slice::from_raw_parts(data.cast::<u8>(), check.len as usize).to_vec()
        };
        // SAFETY: as above.
        unsafe { check.back.Unmap(0, None) };
        let counted = match (check.verify)(&got, &check.note) {
            Checked::Same => None,
            Checked::Written => {
                STATS[SKIPPED].fetch_add(1, Relaxed);
                continue;
            }
            Checked::Raced => Some(RACED),
            Checked::Differed => Some(DIFFERED),
            Checked::DifferedUntracked => Some(DIFFERED_UNTRACKED),
        };
        STATS[CHECKED].fetch_add(1, Relaxed);
        if let Some(i) = counted {
            STATS[i].fetch_add(1, Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Fills ahead of the lists, on the ahead threads' compute queue.

/// The ahead threads' [`reserve`]: a slice of their own ring (theirs alone,
/// so its states never meet the lists'), given back by [`ahead_done`] once
/// their list has run (they wait for it).
pub(crate) fn reserve_ahead(
    work: &mut Work,
    layout: &Layout,
    subs: &[Sub],
    start: usize,
    read: usize,
    out_len: u64,
    verify: Option<Verify>,
) -> Result<u64, Why> {
    let (raw, revealed, _) = before_reserve(layout, start, read, out_len)?;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.as_mut().ok_or(Why::NotReady)?;
    if state.ahead.is_none() {
        // (Batches of 16 MB of title memory, two threads.)
        state.ahead = make_ring(
            mb("VICTORY_GPU_DETILE_AHEAD_MB", 64, 32, 512),
            "the ahead ring",
        );
    }
    let parts = state.parts(layout, subs, read, out_len)?;
    let ring = state.ahead.as_mut().ok_or(Why::NotReady)?;
    if out_len > ring.arena.size() {
        return Err(Why::TooBig);
    }
    let at = ring.arena.alloc(out_len).ok_or(Why::Full)?;
    let out = ring.gpu + at;
    jobs(work, parts, raw, read, out);
    work.slices.push((at, out_len));
    confirm_fill(state, work, start, read, raw);
    if let Some(verify) = verify {
        let note = Note {
            path: Path::Ahead,
            revealed,
            card_pages: crate::um::card_pages_in(start, read),
        };
        work.checks.push((at, out_len, verify, note));
    }
    STATS[CARD].fetch_add(1, Relaxed);
    STATS[AHEAD_FILLS].fetch_add(1, Relaxed);
    STATS[CARD_BYTES].fetch_add(read as u64, Relaxed);
    drop(guard);
    status();
    Ok(at)
}

/// The ahead threads' ring: the source of their copies.
pub(crate) fn ahead_ring() -> Option<ID3D12Resource> {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|s| s.ahead.as_ref().map(|r| r.buffer.clone()))
}

/// Records `work` into an ahead thread's compute list, ahead of its copies:
/// the ring COMMON -> UNORDERED_ACCESS, the dispatches, UNORDERED_ACCESS ->
/// COPY_SOURCE and the checks' read-backs; [`record_ahead_after`] follows
/// the copies.
pub(crate) fn record_ahead(list: &ID3D12GraphicsCommandList, work: Work) -> Option<Held> {
    if work.jobs.is_empty() {
        return None;
    }
    let host = crate::host::host()?;
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.as_ref()?;
    let ring = &state.ahead.as_ref()?.buffer;
    let checks = read_backs(host, work.checks);
    // SAFETY: an open compute list; the ring, the probe buffer and the table
    // buffer live for the run, title memory's mirrors too; every job checked
    // when reserved.
    unsafe {
        list.ResourceBarrier(&[
            crate::host::transition(
                ring,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            everything_barrier(),
        ]);
        record_probes(list, state, &work.probes);
        dispatch(list, state, &work.jobs);
        list.ResourceBarrier(&[crate::host::transition(
            ring,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for check in &checks {
            list.CopyBufferRegion(&check.back, 0, ring, check.at, check.len);
        }
    }
    STATS[DISPATCHES].fetch_add(work.jobs.len() as u64, Relaxed);
    Some(Held {
        ring: true,
        slices: work.slices,
        checks,
        probes: work
            .probes
            .into_iter()
            .map(|(p, _, at, _)| (p, at))
            .collect(),
    })
}

/// After an ahead list's copies from the ring: back to the common state.
pub(crate) fn record_ahead_after(list: &ID3D12GraphicsCommandList) {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ring) = guard.as_ref().and_then(|s| s.ahead.as_ref()) else {
        return;
    };
    // SAFETY: an open list; the ring lives for the run.
    unsafe {
        list.ResourceBarrier(&[crate::host::transition(
            &ring.buffer,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
}

/// An ahead thread's list has run (it waited for it): its slices go back
/// now and its checks are compared.
pub(crate) fn ahead_done(held: Held) {
    {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.as_mut() {
            if let Some(ring) = state.ahead.as_mut() {
                for (at, len) in &held.slices {
                    ring.arena.release(*at, *len, 0);
                }
            }
            // Its probes have run too: landed by the `poll` below.
            state
                .probes
                .extend(held.probes.into_iter().map(|(p, at)| (p, at, 0)));
        }
    }
    land(held.checks);
    poll();
}

/// Every ten seconds, with the switch on: what was detiled where, what the
/// CPU still read and detiled and why, and why first fills went the CPU's
/// way.
fn status() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let s = |i: usize| STATS[i].load(Relaxed);
    let (used, size) = STATE
        .try_lock()
        .ok()
        .and_then(|g| {
            g.as_ref()
                .map(|st| (st.ring.arena.used() >> 20, st.ring.arena.size() >> 20))
        })
        .unwrap_or((0, 0));
    let named = |names: &[&str], at: usize| -> String {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{name} {}", s(at + i)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let pairs = |names: &[&str], counts: &[[AtomicU64; 2]]| -> String {
        names
            .iter()
            .zip(counts)
            .map(|(name, [n, bytes])| {
                format!(
                    "{name} {} ({} MB)",
                    n.load(Relaxed),
                    bytes.load(Relaxed) >> 20
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let c = |i: usize| CHECKS[i].load(Relaxed);
    tracing::info!(
        "gpu detile: on the card {} fills ({} refills, {} ahead; {} MB of title memory, {} dispatches); \
         first fills by memory: {}; first fills the CPU's ({} MB of title memory): {}; \
         CPU reads by cause: {}; CPU detiles by cause (MB of staging): {}; \
         later checks: {} with no byte read, {} by the card's probe ({} probes, {} MB probed); \
         ring {} of {} MB (peak {} MB); \
         verify: fills {} compared, {} written since, {} differed, {} differed untracked, {} raced; \
         probes {} compared, {} differed, {} raced; \
         confirmations of fills picked by index: {} same, {} differed (filled again), {} not confirmed",
        s(CARD),
        s(REFILLS),
        s(AHEAD_FILLS),
        s(CARD_BYTES) >> 20,
        s(DISPATCHES),
        pairs(&KINDS, &FIRSTS),
        s(REFUSED_BYTES) >> 20,
        named(&WHYS, WHY_AT),
        pairs(&CAUSES, &READS),
        pairs(&CAUSES, &DETILES),
        c(0),
        c(1),
        s(PROBES),
        s(PROBE_BYTES) >> 20,
        used,
        size,
        s(PEAK) >> 20,
        s(CHECKED),
        s(SKIPPED),
        s(DIFFERED),
        s(DIFFERED_UNTRACKED),
        s(RACED),
        s(PROBES_CHECKED),
        s(PROBES_DIFFERED),
        s(PROBES_RACED),
        CONFIRMS[0].load(Relaxed),
        CONFIRMS[1].load(Relaxed),
        CONFIRMS[2].load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Pipes, Swizzle};

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, block: u32, depth: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth,
            mips,
            element_bytes: bpe,
            block,
            samples: 1,
            swizzle,
        }
    }

    /// What goes to the card: BC1 (8-byte blocks), BC3 and BC7 (16-byte
    /// blocks) and RGBA8, odd and power-of-two sizes with mip tails, arrays,
    /// in every plain mode.
    fn layouts() -> Vec<Layout> {
        let mut out = Vec::new();
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            out.push(Layout::new(&desc(1024, 512, 11, 16, 4, 1, swizzle)).unwrap());
            out.push(Layout::new(&desc(300, 200, 9, 16, 4, 3, swizzle)).unwrap());
            out.push(Layout::new(&desc(512, 512, 10, 8, 4, 2, swizzle)).unwrap());
            out.push(Layout::new(&desc(109, 71, 7, 8, 4, 1, swizzle)).unwrap());
            out.push(Layout::new(&desc(257, 129, 9, 4, 1, 3, swizzle)).unwrap());
            out.push(Layout::new(&desc(96, 64, 7, 4, 1, 1, swizzle)).unwrap());
        }
        // 3D: thick blocks (4 KiB and 64 KiB `S`), thin (`D`, linear), BC.
        let mut deep = 0;
        for (swizzle, w, h, d, bpe, block) in [
            (Swizzle::SW_4KB_S, 64, 32, 16, 4, 1),
            (Swizzle::SW_64KB_S, 40, 24, 9, 8, 1),
            (Swizzle::SW_64KB_S, 128, 64, 6, 16, 4),
            (Swizzle::SW_64KB_D, 100, 60, 5, 4, 1),
            (Swizzle::LINEAR, 33, 17, 3, 4, 1),
        ] {
            let mips = 32 - u32::max(w, h).max(d).leading_zeros();
            // (Modes a 3D texture cannot use are no layout: left out.)
            if let Ok(l) = Layout::new(&Desc {
                dimension: Dimension::Tex3d,
                ..desc(w, h, mips, bpe, block, d, swizzle)
            }) {
                deep += 1;
                out.push(l);
            }
        }
        assert!(deep >= 2, "{deep}");
        assert!(out.iter().any(|l| l.thick), "a thick layout among them");
        out
    }

    /// A ring slice laid out as a staging buffer: subresources mip by mip,
    /// slice by slice, rows at 256-byte pitches, 512-byte placements, the
    /// last row of the last unpadded (as `GetCopyableFootprints` lays them).
    fn subs(l: &Layout) -> (Vec<Sub>, u64) {
        let n = u64::from(l.desc.element_bytes);
        let mut subs = Vec::new();
        let mut at = 0u64;
        let mut end = 0;
        // A 3D texture's subresources are its mips, every depth slice in one.
        let slices = if l.desc.dimension == Dimension::Tex3d {
            1
        } else {
            l.slices
        };
        for slice in 0..slices {
            for mip in 0..l.desc.mips {
                let m = l.mips[mip as usize];
                let pitch = (u64::from(m.width) * n).next_multiple_of(256);
                let plane = pitch * u64::from(m.height);
                at = at.next_multiple_of(512);
                subs.push(Sub {
                    mip,
                    slice,
                    offset: at,
                    row_pitch: pitch,
                    rows: m.height,
                    depth: m.depth,
                    width: m.width * l.desc.block,
                });
                end = at
                    + plane * u64::from(m.depth - 1)
                    + pitch * u64::from(m.height - 1)
                    + u64::from(m.width) * n;
                at += plane * u64::from(m.depth);
            }
        }
        (subs, end)
    }

    #[test]
    fn the_arena_fills_refuses_and_frees_by_fence() {
        let mut a = Arena::new(4 * GRAIN);
        let x = a.alloc(GRAIN).unwrap();
        let y = a.alloc(2 * GRAIN - 1).unwrap();
        assert_eq!(a.used(), 3 * GRAIN);
        assert_eq!(a.alloc(2 * GRAIN), None, "full: refused, not waited for");
        let z = a.alloc(1).unwrap();
        assert_eq!(a.alloc(1), None);
        a.release(y, 2 * GRAIN - 1, 7);
        a.release(x, GRAIN, 5);
        assert_eq!(
            a.alloc(1),
            None,
            "nothing free until the card passes the fences"
        );
        a.reclaim(5);
        assert_eq!(a.alloc(2 * GRAIN), None, "x alone is free");
        a.reclaim(7);
        assert_eq!(a.alloc(3 * GRAIN), Some(0));
        a.release(0, 3 * GRAIN, 0);
        a.release(z, 1, 0);
        assert_eq!(a.used(), 0);
        assert_eq!(a.alloc(4 * GRAIN), Some(0));
        assert_eq!(Arena::new(GRAIN - 1).alloc(1), None);
    }

    /// Every subresource of every layout, its packed table run as the shader
    /// runs it (array slices by slice 0's table and a shift), writes into the
    /// ring slice what the CPU's detile writes into the staging buffer, byte
    /// for byte, and nothing outside its rows.
    #[test]
    fn packed_tables_gather_as_the_cpu_detiles() {
        let mut checked = 0;
        for l in layouts() {
            assert_eq!(shape(&l), Ok(()));
            let raw: Vec<u8> = (0..l.size)
                .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                .collect();
            let (subs, out_len) = subs(&l);
            let mut cpu = vec![0xccu8; out_len as usize];
            let mut card = cpu.clone();
            let n = l.desc.element_bytes as usize;
            for sub in &subs {
                let pitch = sub.row_pitch as usize;
                let bytes = part_bytes(sub, out_len) as usize;
                let at = sub.offset as usize;
                l.detile(
                    &raw,
                    sub.mip,
                    sub.slice,
                    &mut cpu[at..at + bytes],
                    pitch,
                    pitch * sub.rows as usize,
                )
                .unwrap();
                let (keyed, shift) = table_slice(&l, sub.slice);
                assert_eq!(keyed, 0);
                let table = l
                    .copy_table(sub.mip, keyed, pitch, pitch * sub.rows as usize)
                    .unwrap();
                let p = pack(&table).unwrap();
                assert!(
                    shift + p.tiled_end <= l.size,
                    "{:?} mip {} slice {}",
                    l.desc,
                    sub.mip,
                    sub.slice
                );
                assert!(p.linear_end <= bytes as u64);
                assert!(
                    p.words
                        .chunks(3)
                        .take(p.runs as usize)
                        .all(|r| u64::from(r[2]) <= RUN_MOST && r[2] % 4 == 0)
                );
                // Two dispatches' worth of rows, as a table of more than
                // 65,535 rows is cut.
                let half = p.rows / 2;
                for rows in [0..half, half..p.rows] {
                    emulate(
                        &p.words,
                        p.runs,
                        rows,
                        shift as u32,
                        &raw,
                        &mut card,
                        sub.offset as u32,
                        (sub.offset + bytes as u64) as u32,
                    );
                }
                checked += 1;
                let m = l.mips[sub.mip as usize];
                for z in 0..m.depth as usize {
                    for y in 0..m.height as usize {
                        let row = at + z * pitch * sub.rows as usize + y * pitch;
                        let len = m.width as usize * n;
                        assert_eq!(
                            &card[row..row + len],
                            &cpu[row..row + len],
                            "{:?} mip {} slice {} z {z} row {y}",
                            l.desc,
                            sub.mip,
                            sub.slice
                        );
                    }
                }
            }
            // Padding and gaps between subresources: untouched by either.
            assert!(cpu == card, "{:?}", l.desc);
        }
        assert!(checked > 300, "{checked}");
    }

    /// The shader's bounds: a table moved past the memory reads nothing, and
    /// nothing is written past the subresource's end.
    #[test]
    fn words_outside_the_bounds_are_left_out() {
        let l = Layout::new(&desc(64, 64, 1, 16, 4, 1, Swizzle::SW_64KB_S)).unwrap();
        let p = pack(&l.copy_table(0, 0, 256, 256 * 16).unwrap()).unwrap();
        let raw = vec![7u8; p.tiled_end as usize];
        let mut out = vec![0u8; 4096];
        emulate(&p.words, p.runs, 0..p.rows, 0, &raw, &mut out, 0, 100);
        assert!(out[100..].iter().all(|&b| b == 0), "nothing past the end");
        assert!(out[..96].iter().all(|&b| b == 7));
        let mut tail = vec![0u8; 4096];
        emulate(
            &p.words,
            p.runs,
            0..p.rows,
            1 << 30,
            &raw,
            &mut tail,
            0,
            4096,
        );
        assert!(tail.iter().all(|&b| b == 0), "nothing read past the memory");
    }

    /// The probe's words: one a KiB, the last one's missing bytes as zeros;
    /// a change of one byte changes its KiB's word and no other.
    #[test]
    fn probe_words_tell_each_kib_apart() {
        let mut bytes: Vec<u8> = (0..10_000u32)
            .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
            .collect();
        let before = chunk_hashes(&bytes);
        assert_eq!(before.len(), 10);
        assert_eq!(
            chunk_hashes(&bytes),
            before,
            "the same bytes, the same words"
        );
        for at in [0, 1023, 1024, 5000, 9_999] {
            bytes[at] ^= 0x40;
            let after = chunk_hashes(&bytes);
            for (c, (a, b)) in before.iter().zip(&after).enumerate() {
                assert_eq!(a != b, c == at / CHUNK, "byte {at}, word {c}");
            }
            bytes[at] ^= 0x40;
        }
        // Equal KiBs at other places have other words (the place is in it).
        let zeros = chunk_hashes(&[0u8; 4096]);
        assert!(zeros.windows(2).all(|w| w[0] != w[1]));
        // A tail of zeros reads as the bytes it stands for.
        let mut padded = bytes[..9_000].to_vec();
        let short = chunk_hashes(&padded);
        padded.resize(9_216, 0);
        assert_eq!(chunk_hashes(&padded), short);
    }

    /// The card fills only what the copy reads: a footprint wider, taller
    /// or deeper than the layout's mip (or narrower) is refused.
    #[test]
    fn footprints_must_be_the_mip() {
        let l = Layout::new(&desc(300, 200, 9, 16, 4, 1, Swizzle::SW_64KB_S)).unwrap();
        let m = l.mips[2];
        let sub = |width, rows, depth| Sub {
            mip: 2,
            slice: 0,
            offset: 0,
            row_pitch: 4096,
            rows,
            depth,
            width,
        };
        // BC: 4x4 texel blocks; a footprint's width is texels, rounded up.
        assert!(footprint_fits(&l, &sub(m.width * 4, m.height, 1)));
        assert!(footprint_fits(&l, &sub(m.width * 4 - 3, m.height, 1)));
        assert!(!footprint_fits(&l, &sub(m.width * 4 + 4, m.height, 1)));
        assert!(!footprint_fits(&l, &sub(m.width * 4, m.height + 1, 1)));
        assert!(!footprint_fits(&l, &sub(m.width * 4, m.height - 1, 1)));
        assert!(!footprint_fits(&l, &sub(m.width * 4, m.height, 2)));
        assert!(!footprint_fits(
            &l,
            &Sub {
                mip: 9,
                ..sub(4, 1, 1)
            }
        ));
    }

    /// A confirmation compares the probe taken ahead of the fill with the
    /// second one: the same words confirm the fill; others count as differed
    /// (and the texture is filled again); a failed probe leaves it
    /// unconfirmed. One still waiting stays.
    #[test]
    fn confirmations_compare_the_two_probes() {
        let landed = |words: Vec<u64>| {
            let p = Arc::new(Probe {
                start: 0x40_0000,
                len: 2048,
                asked: 0,
                state: AtomicU8::new(0),
                words: Mutex::new(Vec::new()),
            });
            p.land(words);
            p
        };
        let waiting = Arc::new(Probe {
            start: 0x40_0000,
            len: 2048,
            asked: 0,
            state: AtomicU8::new(0),
            words: Mutex::new(Vec::new()),
        });
        let failed = landed(Vec::new());
        failed.fail();
        let before: Vec<u64> = CONFIRMS.iter().map(|c| c.load(Relaxed)).collect();
        let c = |second: Arc<Probe>| Confirmation {
            start: 0x40_0000,
            len: 2048,
            first: landed(Vec::new()),
            words: Some(vec![1, 2]),
            second: Some(second),
        };
        CONFIRMING.lock().unwrap().extend([
            c(landed(vec![1, 2])),
            c(landed(vec![1, 3])),
            c(failed),
            c(waiting.clone()),
        ]);
        confirmations();
        let after: Vec<u64> = CONFIRMS.iter().map(|c| c.load(Relaxed)).collect();
        assert!(after[0] > before[0] && after[1] > before[1] && after[2] > before[2]);
        assert!(
            CONFIRMING
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.second.as_ref().is_some_and(|s| Arc::ptr_eq(s, &waiting)))
        );
        CONFIRMING.lock().unwrap().clear();
    }

    /// A probe waits, then lands its words once (they are taken), or fails.
    #[test]
    fn a_probe_lands_or_fails() {
        let p = Probe {
            start: 0,
            len: 3000,
            asked: 0,
            state: AtomicU8::new(0),
            words: Mutex::new(Vec::new()),
        };
        assert!(matches!(p.outcome(), Probed::Waiting));
        p.land(vec![1, 2, 3]);
        assert!(matches!(p.outcome(), Probed::Landed(w) if w == [1, 2, 3]));
        p.fail();
        assert!(matches!(p.outcome(), Probed::Failed));
        // Without a card no probe is had: failed at once.
        assert!(matches!(
            probe(0x10_0000, 4096, 1).outcome(),
            Probed::Failed
        ));
        assert!(!probes_waiting());
    }

    /// An arena of a smaller grain (the probe buffer's) rounds to it.
    #[test]
    fn an_arena_of_a_small_grain() {
        let mut a = Arena::with_grain(1024, 256);
        assert_eq!(a.alloc(1), Some(0));
        assert_eq!(a.alloc(300), Some(256));
        assert_eq!(a.used(), 768);
        assert_eq!(a.alloc(512), None);
        a.release(0, 1, 0);
        assert_eq!(a.alloc(200), Some(0));
    }

    /// The log line names every reason and every kind of memory.
    #[test]
    fn every_reason_and_kind_has_a_name() {
        assert_eq!(WHYS.len(), Why::NotReady as usize + 1);
        assert_eq!(KINDS.len(), Kind::Plain as usize + 1);
        assert_eq!(CAUSES.len(), Cause::Untracked as usize + 1);
        assert_eq!(WHY_AT + WHYS.len(), REFUSED_BYTES);
        assert!(PEAK < STATS.len());
    }

    /// What `pack` refuses, and what it leaves whole.
    #[test]
    fn pack_refuses_narrow_and_keeps_xor_runs_whole() {
        // R8 in a 64 KiB block: its narrow levels are not in words.
        let r8 = Layout::new(&desc(256, 256, 9, 1, 1, 1, Swizzle::SW_64KB_S)).unwrap();
        assert_eq!(
            pack(&r8.copy_table(8, 0, 256, 256).unwrap()),
            Err(Why::Unaligned)
        );
        assert_eq!(shape(&r8), Err(Why::Narrow));
        // Linear rows are one run, cut into 64-byte pieces.
        let lin = Layout::new(&desc(256, 4, 1, 4, 1, 1, Swizzle::LINEAR)).unwrap();
        let p = pack(&lin.copy_table(0, 0, 1024, 4096).unwrap()).unwrap();
        assert_eq!((p.runs, p.rows), (16, 4));
        // An XOR mode's runs stay whole (the row's XOR is applied to a run's
        // start), and the card does not take the mode.
        let x = Layout::for_gpu(
            &desc(256, 256, 1, 4, 1, 1, Swizzle::SW_64KB_Z_X),
            Pipes::SERIES_X,
            0x2d,
        )
        .unwrap();
        let t = x.copy_table(0, 0, 1024, 1024 * 256).unwrap();
        let p = pack(&t).unwrap();
        assert_eq!(p.runs as usize, t.runs.len());
        assert_eq!(shape(&x), Err(Why::Shape));
        // 3D, thin and thick, is the card's.
        let deep = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            ..desc(64, 32, 1, 4, 1, 16, Swizzle::SW_4KB_S)
        })
        .unwrap();
        assert_eq!(shape(&deep), Ok(()));
        // Offsets past 32 bits are refused, not wrapped.
        let mut big = lin.copy_table(0, 0, 1024, 4096).unwrap();
        big.rows[3].tiled = 1 << 32;
        assert_eq!(pack(&big), Err(Why::TooBig));
    }
}
