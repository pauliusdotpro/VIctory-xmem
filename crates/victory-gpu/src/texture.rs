//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod action_memory;
pub(crate) mod ahead;
pub(crate) mod ledger;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_UINT,
};
use windows::core::Interface;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// The staging buffer: made with the staging state, or (with
    /// `VICTORY_GPU_DETILE=1`) when the CPU first detiles into it or a copy
    /// first reads it, which a texture the card fills never does.
    buffer: std::sync::OnceLock<Buffer>,
    /// The host texture's resource and description, to name a buffer made
    /// late: resource, width, height, depth or layers, DXGI format.
    named: (usize, u64, u32, u16, i32),
    from_recheck: std::sync::atomic::AtomicBool,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    shape: [u32; 4],
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a list's prelude last
    /// uploaded it, and whether one has uploaded it at all: a list's prelude
    /// records `CopyTextureRegion` at submission time (after `refresh()`)
    /// only when `!uploaded || dirty`.
    dirty: std::sync::atomic::AtomicBool,
    dirty_levels: std::sync::atomic::AtomicU32,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it (0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Its first fill is to be detiled on the card (`crate::detile`) by the
    /// prelude that uploads it, not into the staging buffer.
    card: std::sync::atomic::AtomicBool,
    /// The asking that fill went by (bit 63: the guards' asking), for
    /// `VICTORY_GPU_DETILE_VERIFY`.
    card_asked: std::sync::atomic::AtomicU64,
    /// That fill is a refill (1), one an audit's probe asked for (2), or a
    /// first fill (0): its way, for the verify.
    card_refill: std::sync::atomic::AtomicU8,
}

/// What a fill by the card (`crate::detile`) went by: the write watch's
/// asking, the guards', or nothing (a texture picked by index).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Track {
    Watched = 0,
    Guarded = 1,
    Picked = 2,
}

thread_local! {
    /// The thread fills textures ahead of the lists (`ahead`): a fill the
    /// card does not take there is the CPU's, into the staging buffer.
    pub(crate) static AHEAD_FILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread fills on the CPU what the card was to fill
    /// (`Staging::fill_on_cpu`): what it reads and detiles is counted so.
    static FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A staging buffer.
struct Buffer {
    /// A buffer of its own, or the block `_piece` is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    data: *mut u8,
}

/// A staging buffer of `total` bytes: a piece of the pool's blocks, or a
/// buffer of its own named by `named` (`Staging::named`); `None` while the
/// residency turns uploads down, or without memory.
fn stage(total: u64, named: (usize, u64, u32, u16, i32)) -> Option<Buffer> {
    let host = host()?;
    match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => Some(Buffer {
            buffer,
            base,
            _piece: Some(piece),
            data,
        }),
        None => {
            if crate::residency::upload_refused() {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.texture_staging(total)?;
            let (resource, width, height, depth, format) = named;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {:?} {width}x{height}x{depth} f{format}",
                    resource as This
                )
            });
            Some(Buffer {
                buffer,
                base: 0,
                _piece: None,
                data,
            })
        }
    }
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    /// The fingerprint of the bytes `hash` is of ([`print_of`]); 0: none.
    print: u64,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    levels: Vec<Level>,
    /// The host copy was filled by the card at asking `asked`
    /// (`crate::detile`) and no hash of those bytes was taken: the first
    /// hash taken while no write was seen since is what it holds.
    unhashed: bool,
    /// Filled by the card in guarded memory and audited by its probes.
    audit: Option<Audit>,
}

/// The card's audit of a guarded host copy it filled
/// (`crate::detile::probe`), in place of the CPU's hash: the probe words of
/// what the host copy holds (`None` while the probe taken ahead of its fill
/// is on its way), a probe on its way, the frame the next probe is due and
/// the frames between two, and the stamp version of its memory at the fill.
///
/// Sound as the CPU's audit is: the guards (and versions) tell every write
/// they see at once, as before; the probe that goes ahead of a fill reads
/// the memory before the fill does, so a write between them shows in the
/// next probe as a change (and is refilled), never the other way round; a
/// probe that differs from the words the host copy holds is a change the
/// guards did not see, refilled. One probe every `AUDIT_FRAMES` frames, as
/// the CPU's hash; every frame where some view of the memory is not guarded
/// (where the CPU hashed at every check). Its answer comes a submission or
/// more later than the CPU's did.
struct Audit {
    held: Option<Vec<u64>>,
    probe: Option<Arc<crate::detile::Probe>>,
    due: u64,
    every: u64,
    version: Option<u64>,
}

impl Audit {
    /// The audit of a fill by the guards' asking `asked` of the `len` bytes
    /// at `start`, whose stamp was `stamp`: its probe asked for now, to go
    /// ahead of the fill.
    fn new(start: usize, len: usize, asked: u64, stamp: Option<(u64, bool)>) -> Audit {
        let every = if stamp.is_some_and(|s| s.1) {
            AUDIT_FRAMES
        } else {
            1
        };
        Audit {
            held: None,
            probe: Some(crate::detile::probe(start, len, asked)),
            due: crate::frame::current() + every,
            every,
            version: stamp.map(|s| s.0),
        }
    }
}

impl Last {
    /// Nothing asked, hashed or filled yet.
    fn untouched(&self) -> bool {
        self.asked == 0
            && self.hash.is_none()
            && self.levels.is_empty()
            && self.partial.is_none()
            && !self.unhashed
            && self.audit.is_none()
    }
}

/// `Staging::card_asked` of a fill by asking `asked` of what `track` says.
fn card_asked(asked: u64, track: Track) -> u64 {
    asked & !(3 << 62) | (track as u64) << 62
}

/// The asking and the track of `Staging::card_asked`'s word.
fn card_asked_of(word: u64) -> (u64, Track) {
    let track = match word >> 62 {
        0 => Track::Watched,
        1 => Track::Guarded,
        _ => Track::Picked,
    };
    (word & !(3 << 62), track)
}

enum Levels {
    Done(usize),
    Whole,
}

#[derive(Default, Clone, Copy)]
struct Level {
    version: u64,
    hash: Option<Digest>,
    checked: u64,
    blind: bool,
    /// Filled by the card, no hash taken (as [`Last::unhashed`]).
    card: bool,
}

pub(crate) fn version_counts() -> [u64; 4] {
    VERSION_COUNTS
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

static VERSION_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames between two hashes of a guarded texture nothing told a write of:
/// the audit of the guards. No run has found a change by it (the play logs
/// and the bench count them: `texture_unguarded_changes`, "audit misses").
const AUDIT_FRAMES: u64 = 120;

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    source: usize,
    buffer: Option<ID3D12Resource>,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

fn reinterprets(written: DXGI_FORMAT, read: DXGI_FORMAT) -> bool {
    let integer = |f: DXGI_FORMAT| f == DXGI_FORMAT_R32_UINT || f == DXGI_FORMAT_R32_SINT;
    let shared = |f: DXGI_FORMAT| f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    (integer(written) && shared(read)) || (shared(written) && integer(read))
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) if through.source == from.as_raw() as usize => through.clone(),
            _ => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let buffer = if reinterprets(of_from.Format, of_to.Format) {
                    None
                } else {
                    let Some(buffer) = host.uav_buffer(bytes[0]) else {
                        return false;
                    };
                    crate::host::name(&buffer, || {
                        format!(
                            "alias copy {}x{} f{} to f{}",
                            of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                        )
                    });
                    Some(buffer)
                };
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    direct = buffer.is_none(),
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    source: from.as_raw() as usize,
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    list.first_use(placed as usize);
    let new_source = list.alias_source_changed(to, from);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list
        .transition(source, COPY_SOURCE)
        .map(|(texture, before)| {
            let state = crate::host::legal_state(texture, COPY_SOURCE);
            let barrier = crate::host::transition(
                texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(state as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
            before
        });
    if !new_source && before.is_none() {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    let _port = crate::host::rtstamps::port(|| &list.list, "port: alias copy");
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    let Some(buffer) = &through.buffer else {
        unsafe {
            for index in 0..through.parts.len() {
                list.list
                    .CopyTextureRegion(&part(to, index), 0, 0, 0, &part(from, index), None);
            }
        }
        restore(list, source, before);
        return true;
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, read, common)]);
    }
    list.keep(buffer);
    restore(list, source, before);
    true
}

fn restore(list: &HostList, source: This, before: Option<u32>) {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
}

fn cost_profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COSTS").is_some_and(|v| v == "1"))
}

thread_local! {
    static COST: std::cell::Cell<Option<[u64; 4]>> = const { std::cell::Cell::new(None) };
    static READ_PROFILE: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
}

#[cfg(feature = "diagnostics")]
pub(crate) struct ReadProfile(u64, usize, usize);

#[cfg(feature = "diagnostics")]
pub(crate) fn read_profile(src: usize, len: usize) -> Option<ReadProfile> {
    if len < 64 << 10 || !cost_profile() || !COST.with(|c| c.get().is_some()) {
        return None;
    }
    let pages = crate::um::card_pages(src, len);
    let class = if pages == 0 {
        0
    } else if crate::um::dedicated_vram(src, len) {
        2
    } else {
        1
    };
    let (u, k) = crate::copystat::thread_times();
    Some(ReadProfile(u + k, class, len))
}

#[cfg(feature = "diagnostics")]
impl Drop for ReadProfile {
    fn drop(&mut self) {
        let (u, k) = crate::copystat::thread_times();
        READ_PROFILE.with(|c| {
            let mut v = c.get();
            v[self.1] += self.2 as u64;
            v[self.1 + 3] += (u + k).saturating_sub(self.0);
            c.set(v);
        });
    }
}

pub(crate) struct Cost(usize, Option<crate::clock::Instant>);

pub(crate) fn cost(n: usize) -> Cost {
    Cost(
        n,
        (cost_profile() && COST.with(|v| v.get().is_some())).then(crate::clock::Instant::now),
    )
}

impl Drop for Cost {
    fn drop(&mut self) {
        if let Some(at) = self.1.as_ref() {
            let us = at.elapsed().as_micros() as u64;
            COST.with(|v| {
                v.set(v.get().map(|mut c| {
                    c[self.0] += us;
                    c
                }))
            });
        }
    }
}

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// and the refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = crate::clock::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(
        started.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    const LOCAL: usize = 64 << 10;
    if size <= LOCAL {
        return READ.with(|read| {
            let mut read = read.borrow_mut();
            if read.len() < size {
                read.resize(LOCAL, 0);
            }
            f(&mut read[..size])
        });
    }
    type Pair = std::sync::Mutex<[Option<Box<[u8]>>; 2]>;
    static BINS: [Pair; 8] = [const { Pair::new([None, None]) }; 8];
    if size > 16 << 20 {
        return f(&mut vec![0; size]);
    }
    let width = size.next_power_of_two();
    let bin = &BINS[(width.ilog2() - 17) as usize];
    let available = bin
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter_mut()
        .find_map(Option::take);
    let mut block = available.unwrap_or_else(|| vec![0; width].into_boxed_slice());
    let result = f(&mut block[..size]);
    let mut pair = bin.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = pair.iter_mut().find(|s| s.is_none()) {
        *slot = Some(block);
    }
    result
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes of staging buffers alive ([`crate::residency`]).
pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        // (A texture the card filled may never have had one.)
        if self.buffer.get().is_some() {
            STAGED[0].fetch_sub(1, Relaxed);
            STAGED[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} staging buffers of textures let go ({} KiB), held by no list",
                bytes >> 10
            )
        });
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    // A fill of it ahead of the lists on our threads' queue
    // (`ahead`, `crate::detile`) runs to its end before the list that writes
    // it records that write (no fill lands over it after), and none is
    // taken from now on.
    if crate::detile::ahead_queue()
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        ahead::listed(&copy);
    }
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default)
            .insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe {
            std::ptr::from_ref(&desc)
                .cast::<[u32; 14]>()
                .read_unaligned()
        };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    at as u64,
                    (
                        bytes,
                        words[4],
                        words[6],
                        words[7],
                        words[8],
                        resource as usize,
                    ),
                );
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    let written = set.as_mut().is_some_and(|set| set.remove(&resource));
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    if written {
        HOST_WRITTEN_AT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, d| d.5 != resource);
    }
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Registers, once per list, `resource`'s staging buffer so that at submission
/// time its memory is refreshed and, if changed (or never uploaded), copied
/// into its host texture on the list's prelude command list.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    let _cost = cost(2);
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane)
                .wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41))
                ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len)
        ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(pub(crate) u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    // At submission time, `staging.refresh()` runs first (in parallel via
    // `Batch::refresh_front` or `Batch::refresh_textures`), and only then does
    // `PreludeUpload::finish_refresh` decide whether the list's prelude must
    // record `CopyTextureRegion`. This guarantees zero frames of latency when
    // title memory changes (including 3-buffer Bink video rings) and eliminates
    // the race with submissions joined and lists translated on our threads.
    list.defer_texture(PreludeUpload {
        staging,
        copy,
        _placed: crate::resource::Placed::for_upload(resource),
    });
}

/// Pure claim helper for [`PreludeUpload::finish_refresh`]: returns
/// `Some(first_upload)` when the host texture has never been uploaded or the
/// staging buffer was detiled since the last upload, and `None` when the host
/// texture already holds the staging buffer's current contents.
fn claim_upload(
    uploaded: &std::sync::atomic::AtomicBool,
    dirty: &std::sync::atomic::AtomicBool,
) -> Option<bool> {
    use std::sync::atomic::Ordering::AcqRel;
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

/// A title texture deferred to submission time so `staging.refresh()` runs
/// before deciding whether `HostList::prelude` must record `CopyTextureRegion`.
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    pub(crate) staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    _placed: Option<crate::resource::Placed>,
}

impl PreludeUpload {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        self.staging.memory()
    }

    /// Called on the submitting thread after `self.staging.refresh()` has
    /// completed for this submission. Returns `Some(first_upload)` when the
    /// list's prelude must record `CopyTextureRegion` into `self.copy.texture`.
    pub(crate) fn finish_refresh(&mut self) -> Option<(bool, u32)> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(first_upload) = claim_upload(&self.staging.uploaded, &self.staging.dirty) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        if ledger::on() {
            ledger::filled(&self.staging);
        }
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        self.staging.note_held();
        let levels = self
            .staging
            .dirty_levels
            .swap(0, std::sync::atomic::Ordering::AcqRel);
        Some((
            first_upload,
            if first_upload || levels == 0 {
                u32::MAX
            } else {
                levels
            },
        ))
    }

    /// At the prelude that uploads it: a first fill to be detiled on the
    /// card (`crate::detile`) is added to `work`, and its slice of the ring
    /// is where the copies read from. What the card cannot take now is
    /// detiled on the CPU here, into the staging buffer (`None`).
    pub(crate) fn card_source(&self, work: &mut crate::detile::Work) -> Option<u64> {
        use std::sync::atomic::Ordering::AcqRel;
        let s = &self.staging;
        if !s.card.swap(false, AcqRel) {
            return None;
        }
        let asked = s.card_asked.load(std::sync::atomic::Ordering::Acquire);
        let verify = s.verify(&self.copy.texture, asked);
        let path = match s.card_refill.load(std::sync::atomic::Ordering::Acquire) {
            0 => crate::detile::Path::List,
            1 => crate::detile::Path::Refill,
            _ => crate::detile::Path::ProbeRefill,
        };
        // A fill picked by index is never checked again: confirmed instead.
        let picked = card_asked_of(asked).1 == Track::Picked;
        match crate::detile::reserve(
            work,
            &s.layout,
            &s.subs(),
            s.memory as usize,
            s.read,
            s.bytes,
            path,
            verify,
            picked,
        ) {
            Ok(at) => Some(at),
            Err(why) => {
                crate::detile::refused(why, s.read);
                s.fill_on_cpu();
                None
            }
        }
    }

    /// Records `CopyTextureRegion` onto `cmd_list`
    /// (the prelude command list). `self.copy.texture` must already be in
    /// `D3D12_RESOURCE_STATE_COPY_DEST`. The copies read the staging
    /// buffer, or `from` (the detile ring and the fill's place in it,
    /// `crate::detile`), laid out the same.
    pub(crate) fn record(
        &self,
        cmd_list: &ID3D12GraphicsCommandList,
        levels: u32,
        from: Option<(&ID3D12Resource, u64)>,
    ) {
        let texture = &self.copy.texture;
        if self
            .staging
            .from_recheck
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            action_memory::add(10, 1);
        }
        // The staging buffer lives as long as `self.staging`, which the list's
        // deferred steps hold until the list is reset after GPU completion.
        if ledger::on() {
            let prints = &self.staging.footprints;
            let sent = |i: &usize| *i >= 32 || levels & (1 << *i) != 0;
            let copies = (0..prints.len()).filter(sent).count() as u64;
            let bytes: u64 = (0..prints.len())
                .filter(sent)
                .map(|i| {
                    prints
                        .get(i + 1)
                        .map_or(self.staging.bytes, |next| next.Offset)
                        .saturating_sub(prints[i].Offset)
                })
                .sum();
            ledger::recorded(ledger::STAGED, bytes, copies);
        }
        let (buffer, base) = match from {
            Some(from) => from,
            None => match self.staging.staging_buffer() {
                Some(b) => (&b.buffer, b.base),
                None => {
                    // No memory for a staging buffer now: uploaded later.
                    use std::sync::atomic::Ordering::Release;
                    self.staging.uploaded.store(false, Release);
                    self.staging.dirty.store(true, Release);
                    self.staging.dirty_levels.store(u32::MAX, Release);
                    return;
                }
            },
        };
        for (i, footprint) in self.staging.footprints.iter().enumerate() {
            if i < 32 && levels & (1 << i) == 0 {
                continue;
            }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.staging.first - self.staging.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open prelude list; both locations name live resources.
            unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize)
    };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            None,
            None,
            Some(&mut bytes),
        );
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

impl Staging {
    /// The levels [`Staging::refresh_levels`] checks one by one: each one's
    /// bytes in the texture's memory and its stamp (version, sealed); `None`
    /// where the texture is checked whole.
    fn level_parts(&self) -> Option<[(usize, usize, u64, bool); 32]> {
        if self.layout.slices != 1
            || self.layout.desc.dimension != victory_formats::texture::Dimension::Tex2d
            || self.layout.desc.samples != 1
            || self.footprints.len() > 32
            || self.read < 4096
        {
            return None;
        }
        let start = self.memory as usize;
        let mut parts = [(0, 0, 0, false); 32];
        for (i, dst) in parts.iter_mut().enumerate().take(self.footprints.len()) {
            let mip = &self.layout.mips[self.first as usize + i];
            let lo = mip.offset as usize;
            let bytes = if mip.tail.is_some() {
                self.layout.alignment
            } else {
                u64::from(mip.pitch)
                    * u64::from(mip.rows)
                    * u64::from(self.layout.desc.element_bytes)
            } as usize;
            let hi = lo
                .checked_add(bytes)
                .map(|hi| hi.min(self.read))
                .filter(|&hi| hi > lo)?;
            let (version, sealed) = crate::inplace::texture_stamp(start + lo, start + hi)?;
            *dst = (lo, hi, version, sealed);
        }
        Some(parts)
    }

    fn refresh_levels(&self, last: &mut Last, written: &[(usize, u64)], previous: u64) -> Levels {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(parts) = self.level_parts() else {
            return Levels::Whole;
        };
        let start = self.memory as usize;
        let frame = crate::frame::current();
        last.levels.resize(self.footprints.len(), Level::default());
        let mut dirty = 0u32;
        let mut bytes = 0;
        let mut cached = None;
        with_read(self.read, |tiled| {
            for (i, (&(lo, hi, version, sealed), level)) in
                parts.iter().zip(&mut last.levels).enumerate()
            {
                let first = (start + lo) >> 16;
                let end = (start + hi).div_ceil(1 << 16);
                let w = written.partition_point(|&(page, _)| page < first);
                let clean = previous != 0
                    && written[w..]
                        .iter()
                        .take_while(|&&(page, _)| page < end)
                        .all(|&(_, at)| at <= previous);
                let same = sealed
                    && clean
                    && !level.blind
                    && level.version == version
                    && (level.hash.is_some() || level.card);
                if same && frame.saturating_sub(level.checked) < AUDIT_FRAMES {
                    VERSION_COUNTS[0].fetch_add((hi - lo) as u64, Relaxed);
                    continue;
                }
                if crate::detile::on() {
                    use crate::detile::Cause;
                    crate::detile::set_cause(if FALLBACK.get() {
                        Cause::Fallback
                    } else if previous == 0 && !self.uploaded.load(Relaxed) {
                        Cause::First
                    } else if previous == 0 {
                        Cause::FirstLook
                    } else if same {
                        Cause::Audit
                    } else {
                        Cause::Written
                    });
                }
                if cached != Some((lo, hi)) {
                    if crate::detile::on() {
                        crate::detile::read_by_cpu(hi - lo);
                    }
                    crate::um::residency::keep_in_ram(start + lo, hi - lo);
                    crate::host::copy_mapped(
                        tiled[lo..hi].as_mut_ptr(),
                        self.memory.wrapping_add(lo),
                        hi - lo,
                        false,
                    );
                    bytes += hi - lo;
                    cached = Some((lo, hi));
                }
                let hash = digest(&tiled[lo..hi]);
                if level.card {
                    // Filled by the card (`crate::detile`) with no hash: with
                    // no write seen since that asking, these are its bytes.
                    level.card = false;
                    if same {
                        level.hash = Some(hash);
                    }
                }
                if level.hash != Some(hash) {
                    if same {
                        level.blind = true;
                        VERSION_COUNTS[2].fetch_add(1, Relaxed);
                    }
                    if !self.detile_part(tiled, i, &self.footprints[i], self.rows[i]) {
                        level.hash = None;
                        continue;
                    }
                    level.hash = Some(hash);
                    dirty |= 1 << i;
                }
                level.version = if sealed { version } else { 0 };
                level.checked = frame;
            }
        });
        last.hash = if self.footprints.len() == 1 && parts[0].0 == 0 && parts[0].1 == self.read {
            last.levels[0].hash
        } else {
            None
        };
        last.print = 0;
        last.partial = None;
        if dirty != 0 {
            if crate::detile::on() {
                crate::detile::on_cpu(1, 0);
            }
            if dirty.count_ones() < self.footprints.len() as u32 {
                VERSION_COUNTS[1].fetch_add(1, Relaxed);
            }
            self.dirty_levels
                .fetch_or(dirty, std::sync::atomic::Ordering::Release);
            self.dirty.store(true, std::sync::atomic::Ordering::Release);
        }
        VERSION_COUNTS[3].fetch_add(bytes as u64, Relaxed);
        Levels::Done(bytes)
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`], [`held_print`]).
    fn note_held(&self) {
        let (hash, print) = {
            let last = self.last.lock().unwrap_or_else(|e| e.into_inner());
            (last.hash, last.print)
        };
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) =
            hash.map(|hash| crate::resource::Held {
                first: self.first,
                bytes: self.read as u64,
                hash,
                print,
            });
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = crate::clock::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = crate::clock::Instant::now();
        if cost_profile() {
            COST.with(|v| v.set(Some([0; 4])));
            READ_PROFILE.set([0; 6]);
        }
        let read = self.refresh_timed();
        let us = whole.elapsed().as_micros() as u64;
        if self.from_recheck.load(std::sync::atomic::Ordering::Relaxed) {
            action_memory::add(8, us);
            action_memory::add(9, read as u64);
        }
        REFRESH_WAITS[2].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        if cost_profile() {
            let parts = COST.with(|v| v.take().unwrap_or_default());
            let reads = READ_PROFILE.get();
            ledger::costs(us, parts, reads);
            if us >= 4_000 {
                tracing::info!(us, ?parts, ?reads, read, addr = ?self.memory, span = self.read, format = ?self.layout.desc,
                    card = crate::um::dedicated_vram(self.memory as usize, self.read), "slow texture refresh");
            }
        }
        read
    }

    fn refresh_timed(&self) -> usize {
        use crate::detile::Cause;
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        let on = crate::detile::on();
        // Why the CPU reads what it reads below (`crate::detile`'s line): a
        // fill the card refused at the prelude, a first fill, or a check.
        let fresh = on && self.fresh(last);
        let cause = |c: Cause| {
            if on {
                crate::detile::set_cause(if FALLBACK.get() {
                    Cause::Fallback
                } else if fresh {
                    Cause::First
                } else {
                    c
                });
            }
        };
        if alone && (last.hash.is_some() || last.unhashed) {
            if on {
                crate::detile::checked_quietly();
            }
            return 0;
        }
        // Picked by index for one upload: filled once and never checked
        // again (above), so a fill by the card (`crate::detile`) holds as
        // one by the CPU did. (Those our threads fill ahead of the lists
        // ask `Staging::ahead_on_card` first.)
        if alone && fresh && !AHEAD_FILL.get() {
            crate::detile::first_fill(crate::detile::Kind::Picked, size);
            if self.fill_on_card(last, 0, Track::Picked) {
                last.unhashed = true;
                return 0;
            }
        }
        if !alone
            && let Some((now, written)) =
                waited(1, || crate::watch::writes(start, start + size, false))
        {
            if !last.levels.is_empty() {
                *last = Last::default();
            }
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                if on {
                    crate::detile::checked_quietly();
                }
                return 0;
            }
            if fresh {
                crate::detile::first_fill(crate::detile::Kind::Watched, size);
            }
            // A fill the card detiles (`crate::detile`), the first or one
            // after a write: nothing read here. What it holds is the memory
            // as the card reads it, after this asking; a write after it has
            // a later number, and the next check finds it as above.
            if on && self.fill_on_card(last, now, Track::Watched) {
                last.asked = now;
                last.unhashed = true;
                return 0;
            }
            cause(if last.asked == 0 {
                Cause::FirstLook
            } else {
                Cause::Written
            });
            last.asked = now;
            crate::um::residency::keep_in_ram(start, size);
            if on {
                crate::detile::read_by_cpu(size);
            }
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed whole
        // at every check: 229 MB and 51 ms a frame in a gameplay view where two
        // textures change (run 58). It is guarded now, as buffers in view
        // memory are: a write of the title's to it faults once and is noted, a
        // mapping is announced by the runtime. While neither happened the
        // texture is as it was. The guards cover every view of its pages; as
        // an audit of them the hash is still taken now and then
        // (`AUDIT_FRAMES`), by the texture's address, so the textures take
        // turns. The guard saw no write: a change the hash finds came another
        // way.
        #[cfg(feature = "diagnostics")]
        let mut blind = false;
        // The guards saw no write since the last asking (a first hash of a
        // fill by the card, `Last::unhashed`, is then what it holds).
        let mut quiet = false;
        let mut guards_asked = false;
        // The guards were never asked about it (filled picked by index, or
        // ahead): its first check.
        let mut first_look = false;
        if !alone
            && let Some((now, written)) =
                waited(1, || crate::watch::writes(start, start + size, true))
        {
            if fresh {
                crate::detile::first_fill(crate::detile::Kind::Guarded, size);
            }
            if on && let Some(read) = self.audited_on_card(last, now, &written) {
                return read;
            }
            first_look = last.asked == 0 && last.levels.is_empty();
            // A fill the card detiles (`crate::detile`): the first, or the
            // first check of a host copy filled without asking the guards
            // (which the CPU would read and detile whole). Audited by the
            // card's probes where it has them; else the guards trusted as
            // below: levels checked one by one keep their stamps (all
            // sealed, or the CPU's way), and the first hash taken while no
            // write was seen is what the card filled.
            if on && first_look && crate::detile::probes_ready() {
                if let Some(read) = self.fill_audited_on_card(last, now) {
                    return read;
                }
            } else if on && first_look {
                let parts = self.level_parts();
                let sealed =
                    parts.is_none_or(|parts| parts.iter().take(self.footprints.len()).all(|p| p.3));
                if !sealed {
                    if fresh {
                        crate::detile::refused(crate::detile::Why::Unsealed, size);
                    }
                } else if self.fill_on_card(last, now, Track::Guarded) {
                    let frame = crate::frame::current();
                    *last = Last::default();
                    last.asked = now;
                    last.unhashed = true;
                    if let Some(parts) = parts {
                        last.levels = parts
                            .iter()
                            .take(self.footprints.len())
                            .map(|&(_, _, version, _)| Level {
                                version,
                                hash: None,
                                checked: frame,
                                blind: false,
                                card: true,
                            })
                            .collect();
                    }
                    return 0;
                }
            }
            guards_asked = true;
            match self.refresh_levels(last, &written, last.asked) {
                Levels::Done(bytes) => {
                    last.asked = now;
                    if on && bytes == 0 {
                        crate::detile::checked_quietly();
                    }
                    return bytes;
                }
                Levels::Whole => {}
            }
            if !last.levels.is_empty() {
                *last = Last::default();
            }
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            quiet = unwritten;
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(AUDIT_FRAMES);
            if unwritten && !turn {
                if on {
                    crate::detile::checked_quietly();
                }
                return 0;
            }
            #[cfg(feature = "diagnostics")]
            {
                blind = unwritten;
            }
        }
        if !last.levels.is_empty() {
            *last = Last::default();
        }
        // Neither watched nor guarded: a first fill stays the CPU's
        // (`crate::detile`). Such memory is no view of ours, so no mapping
        // of ours shows it to the card (`crate::um::holds`); and its bytes
        // are hashed at every check anyway.
        if !guards_asked && !alone && fresh {
            use crate::detile::Kind;
            let kind = if !committed(self.memory, size) {
                Kind::Partial
            } else if crate::um::lazy::touches(start, size) {
                Kind::Lazy
            } else if crate::um::touches_card(start, size) {
                Kind::Card
            } else {
                Kind::Plain
            };
            crate::detile::first_fill(kind, size);
            crate::detile::refused(crate::detile::Why::Untracked, size);
        }
        // A change the guard did not see.
        let found_blind = || {
            #[cfg(feature = "diagnostics")]
            if blind {
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if last.partial.is_some_and(|at| frame < at + 30) {
                if on {
                    crate::detile::checked_quietly();
                }
                return 0;
            }
            last.partial = Some(frame);
            if on {
                cause(Cause::Partial);
                crate::detile::read_by_cpu(size);
            }
            crate::um::residency::keep_in_ram(start, size);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            // (Pages gone since a fill by the card: what it holds is not
            // taken for these bytes.)
            last.unhashed = false;
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                last.print = print_of(read, Some(hash)).0;
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind();
            }
            return size;
        }
        crate::um::residency::keep_in_ram(start, size);
        let window = crate::um::lazy::linear(start, size);
        let scattered = window.is_none() && crate::um::lazy::there(start, size).is_some();
        if on {
            cause(if !guards_asked {
                Cause::Untracked
            } else if first_look {
                Cause::FirstLook
            } else if quiet {
                Cause::Audit
            } else {
                Cause::Written
            });
            crate::detile::read_by_cpu(size);
        }
        if scattered || crate::um::touches_card(start, size) {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if std::mem::take(&mut last.unhashed) && quiet {
                    last.hash = Some(hash);
                    last.print = print_of(tiled, Some(hash)).0;
                    return size;
                }
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                last.print = print_of(tiled, Some(hash)).0;
                found_blind();
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size: the pool's
        // window, or the title's own memory, which mapping pages leaves be.
        let tiled = unsafe {
            std::slice::from_raw_parts(
                window.map_or(self.memory, |window| window as *const u8),
                size,
            )
        };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        // The first hash of a fill by the card while the guards saw no
        // write since: what the card filled.
        if std::mem::take(&mut last.unhashed) && quiet {
            last.hash = Some(hash);
            last.print = print_of(tiled, Some(hash)).0;
            return size;
        }
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        last.print = print_of(tiled, Some(hash)).0;
        found_blind();
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A fill of a guarded host copy by the card that the card audits too
    /// (`crate::detile::probe`), by the guards' asking `now`: the probe of
    /// its memory goes ahead of the fill in the same submission and is what
    /// the host copy holds. `None` without the card's probe, or if the card
    /// cannot take the fill (then the CPU's way, as before).
    fn fill_audited_on_card(&self, last: &mut Last, now: u64) -> Option<usize> {
        if !crate::detile::probes_ready() {
            return None;
        }
        let (start, size) = (self.memory as usize, self.read);
        let stamp = crate::inplace::texture_stamp(start, start + size);
        if !self.fill_on_card(last, now, Track::Guarded) {
            return None;
        }
        *last = Last::default();
        last.asked = now;
        last.unhashed = true;
        last.audit = Some(Audit::new(start, size, now, stamp));
        Some(0)
    }

    /// The check of a guarded host copy the card filled and audits
    /// (`Last::audit`), by the guards' asking `now` that found `written`:
    /// nothing read on the CPU. A write the guards saw, or a version that
    /// moved, refills it on the card; so does a probe whose words differ
    /// from those of what it holds. While neither, it is as it was; a probe
    /// is asked for every `Audit::every` frames. `None`: no audit (or the
    /// card can no longer take it): the CPU's way, from scratch.
    fn audited_on_card(
        &self,
        last: &mut Last,
        now: u64,
        written: &[(usize, u64)],
    ) -> Option<usize> {
        use crate::detile::Probed;
        let mut audit = last.audit.take()?;
        let (start, size) = (self.memory as usize, self.read);
        let frame = crate::frame::current();
        let stamp = crate::inplace::texture_stamp(start, start + size);
        let unwritten =
            written.iter().all(|&(_, w)| w <= last.asked) && stamp.map(|s| s.0) == audit.version;
        // The words a probe found, if they differ from what it holds.
        let mut changed = None;
        if unwritten {
            if audit.probe.is_some() {
                // What the card has run is landed by whoever gets there.
                crate::detile::poll();
            }
            match audit.probe.as_ref().map(|p| p.outcome()) {
                Some(Probed::Waiting) => {}
                Some(Probed::Failed) => {
                    // No baseline, or no audit now: the CPU's way.
                    *last = Last::default();
                    return None;
                }
                Some(Probed::Landed(words)) => {
                    audit.probe = None;
                    crate::detile::checked_by_probe();
                    match &audit.held {
                        None => audit.held = Some(words),
                        Some(held) if *held == words => {}
                        Some(_) => changed = Some(words),
                    }
                }
                None => {
                    if audit.held.is_some() && frame >= audit.due {
                        audit.probe = Some(crate::detile::probe(start, size, now));
                        audit.due = frame + audit.every;
                    }
                }
            }
            if changed.is_none() {
                last.asked = now;
                last.audit = Some(audit);
                crate::detile::checked_quietly();
                return Some(0);
            }
        }
        // Written, or found changed: refilled on the card. A probe found the
        // change: its words are what the refill holds at least (a write after
        // them is found by the next audit); else a new probe goes ahead of
        // the refill.
        if !self.fill_on_card(last, now, Track::Guarded) {
            *last = Last::default();
            return None;
        }
        if changed.is_some() {
            self.card_refill
                .store(2, std::sync::atomic::Ordering::Release);
        }
        *last = Last::default();
        last.asked = now;
        last.unhashed = true;
        let mut next = Audit::new(start, size, now, stamp);
        if let Some(words) = changed {
            next.probe = None;
            next.held = Some(words);
        }
        last.audit = Some(next);
        Some(0)
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty_levels
            .store(u32::MAX, std::sync::atomic::Ordering::Release);
        self.dirty.store(true, std::sync::atomic::Ordering::Release);
        if crate::detile::on() {
            // The staging buffer holds all of it now: no fill by the card.
            self.card.store(false, std::sync::atomic::Ordering::Release);
            crate::detile::on_cpu(1, 0);
        }
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            if !self.detile_part(tiled, i, footprint, rows) {
                return;
            }
        }
    }

    fn detile_part(
        &self,
        tiled: &[u8],
        i: usize,
        footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: u32,
    ) -> bool {
        let _cost = cost(3);
        let (mip, slice) = self.part(i);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        // The last row of the last subresource is not padded to its pitch
        // (VIctory 4fc9d70): to the end of the buffer at most, where a
        // block of the pool goes on with another texture's.
        let len = (pitch * rows as usize * f.Depth as usize)
            .min(self.bytes.saturating_sub(footprint.Offset) as usize);
        let Some(buffer) = self.staging_buffer() else {
            return false;
        };
        // SAFETY: the subresource's part of the mapped staging buffer.
        let linear = unsafe {
            std::slice::from_raw_parts_mut(buffer.data.add(footprint.Offset as usize), len)
        };
        if let Err(e) = self
            .layout
            .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
        {
            tracing::warn!(?e, mip, slice, "texture not detiled");
            return false;
        }
        if crate::detile::on() {
            crate::detile::on_cpu(0, len as u64);
        }
        true
    }

    /// The subresources of the staging layout, for `crate::detile`.
    fn subs(&self) -> Vec<crate::detile::Sub> {
        self.footprints
            .iter()
            .zip(&self.rows)
            .enumerate()
            .map(|(i, (f, &rows))| {
                let (mip, slice) = self.part(i);
                crate::detile::Sub {
                    mip,
                    slice,
                    offset: f.Offset,
                    row_pitch: u64::from(f.Footprint.RowPitch),
                    rows,
                    depth: f.Footprint.Depth,
                    width: f.Footprint.Width,
                }
            })
            .collect()
    }

    /// `VICTORY_GPU_DETILE_VERIFY`: the check of a fill by the card into
    /// `texture` by `asked` (`card_asked`), if one is due now.
    fn verify(
        self: &Arc<Self>,
        texture: &ID3D12Resource,
        asked: u64,
    ) -> Option<crate::detile::Verify> {
        crate::detile::check_due().then(|| {
            // SAFETY: a live resource.
            let format = unsafe { texture.GetDesc() }.Format.0 as u32;
            let staging = self.clone();
            // A mapping of its memory changed after this: a race.
            let seq = crate::um::mapping_seq();
            Box::new(move |got: &[u8], note: &crate::detile::Note| {
                staging.verify_card(got, format, asked, seq, note)
            }) as crate::detile::Verify
        })
    }

    /// The first fill of a texture picked by index, on an ahead thread's
    /// compute queue (`texture::ahead`): detiled on the card into the ahead
    /// ring if it can take it (its place there), the state left as by a fill
    /// picked by index (never checked again); else `None` and the CPU's way.
    pub(crate) fn ahead_on_card(
        self: &Arc<Self>,
        texture: &ID3D12Resource,
        work: &mut crate::detile::Work,
    ) -> Option<u64> {
        if !crate::detile::on() {
            return None;
        }
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if !self.fresh(&last) {
            return None;
        }
        crate::detile::first_fill(crate::detile::Kind::Ahead, self.read);
        let verify = self.verify(texture, card_asked(0, Track::Picked));
        match crate::detile::reserve_ahead(
            work,
            &self.layout,
            &self.subs(),
            self.memory as usize,
            self.read,
            self.bytes,
            verify,
        ) {
            Ok(at) => {
                last.unhashed = true;
                Some(at)
            }
            Err(why) => {
                crate::detile::refused(why, self.read);
                None
            }
        }
    }

    /// The staging buffer, made now if it was left for later (`None`: no
    /// memory for it now).
    fn staging_buffer(&self) -> Option<&Buffer> {
        if let Some(buffer) = self.buffer.get() {
            return Some(buffer);
        }
        let made = stage(self.bytes, self.named)?;
        // Another thread may have made one first: then this one goes back.
        if self.buffer.set(made).is_ok() {
            use std::sync::atomic::Ordering::Relaxed;
            STAGED[0].fetch_add(1, Relaxed);
            STAGED[1].fetch_add(self.bytes, Relaxed);
        }
        self.buffer.get()
    }

    /// No fill of the host copy yet, nor any look at its memory: the first
    /// fill is what the next refresh does.
    fn fresh(&self, last: &Last) -> bool {
        !self.uploaded.load(std::sync::atomic::Ordering::Acquire) && last.untouched()
    }

    /// Whether a fill of the whole host copy, the first or one after a write,
    /// by asking `asked` of what `track` says (0 for a texture picked by
    /// index, which asks nothing), is detiled on the card (`crate::detile`)
    /// by the prelude that uploads it. For a first fill why not is counted;
    /// the CPU then does it, as without the switch.
    fn fill_on_card(&self, last: &Last, asked: u64, track: Track) -> bool {
        use std::sync::atomic::Ordering::Release;
        // Not for a fill the card was to do and refused at the prelude
        // (`Staging::fill_on_cpu`): that one is the CPU's, now, into the
        // staging buffer its copies read. (Taken for the card again, the
        // copies read a staging buffer nothing filled.)
        if !crate::detile::on() || FALLBACK.get() {
            return false;
        }
        let first = self.fresh(last);
        if !first && !crate::detile::refills() {
            return false;
        }
        if track == Track::Picked && !crate::detile::picked() {
            return false;
        }
        match crate::detile::eligible(&self.layout, self.memory as usize, self.read) {
            Ok(()) => {
                if !first {
                    crate::detile::refill();
                }
                self.card_refill.store(u8::from(!first), Release);
                self.card_asked.store(card_asked(asked, track), Release);
                self.dirty_levels.store(u32::MAX, Release);
                self.dirty.store(true, Release);
                self.card.store(true, Release);
                true
            }
            Err(why) => {
                if first {
                    crate::detile::refused(why, self.read);
                }
                false
            }
        }
    }

    /// A first fill the card was to detile goes the CPU's way after all (at
    /// the prelude, `crate::detile` refused it): the texture is checked from
    /// scratch now, as a first fill without the switch, into the staging
    /// buffer the prelude's copies then read. (Its upload is this one.)
    fn fill_on_cpu(&self) {
        use std::sync::atomic::Ordering::Release;
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
        FALLBACK.set(true);
        self.refresh();
        FALLBACK.set(false);
        self.dirty.store(false, Release);
        self.dirty_levels.store(0, Release);
    }

    /// `VICTORY_GPU_DETILE_VERIFY`: `got`, what the card's fill by asking
    /// `asked` wrote into its ring slice (laid out as the staging buffer),
    /// against the CPU's detile of the memory as it is now; not compared if
    /// a write was seen since that asking. A difference with the memory
    /// changing under the check (a mapping of it changed since mapping
    /// change `seq`, or a second read on the CPU differs from the first) is
    /// a race; any other is logged with the texture (mode, DXGI format
    /// `format`, size, mip, the first difference and how many bytes of the
    /// subresource differ, over what span).
    fn verify_card(
        &self,
        got: &[u8],
        format: u32,
        asked: u64,
        seq: u64,
        note: &crate::detile::Note,
    ) -> crate::detile::Checked {
        use crate::detile::Checked;
        let (start, size) = (self.memory as usize, self.read);
        let (asked, track) = card_asked_of(asked);
        // A texture picked by index asked nothing: compared all the same,
        // a difference told apart (the memory may have been written since).
        let tracked = track != Track::Picked;
        let unwritten = !tracked
            || crate::watch::writes(start, start + size, track == Track::Guarded)
                .is_some_and(|(_, written)| written.iter().all(|&(_, w)| w <= asked));
        if !unwritten || got.len() as u64 != self.bytes {
            return Checked::Written;
        }
        let n = self.layout.desc.element_bytes as usize;
        with_read(size, |tiled| {
            crate::host::copy_mapped(tiled.as_mut_ptr(), self.memory, size, false);
            let mut expected = vec![0u8; self.bytes as usize];
            for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
                let (mip, slice) = self.part(i);
                let pitch = footprint.Footprint.RowPitch as usize;
                let at = footprint.Offset as usize;
                let len = (pitch * rows as usize * footprint.Footprint.Depth as usize)
                    .min(expected.len().saturating_sub(at));
                if self
                    .layout
                    .detile(
                        tiled,
                        mip,
                        slice,
                        &mut expected[at..at + len],
                        pitch,
                        pitch * rows as usize,
                    )
                    .is_err()
                {
                    return Checked::Written;
                }
                let m = self.layout.mips[mip as usize];
                let width = m.width as usize * n;
                // The texels of the subresource that differ: how many, the
                // first, the last.
                let mut differ = 0usize;
                let mut first = None;
                let mut last_at = 0;
                for z in 0..m.depth as usize {
                    for y in 0..m.height as usize {
                        let row = at + z * pitch * rows as usize + y * pitch;
                        for k in 0..width {
                            if got[row + k] != expected[row + k] {
                                differ += 1;
                                first.get_or_insert((row + k, y, k));
                                last_at = row + k;
                            }
                        }
                    }
                }
                let Some((offset, row, in_row)) = first else {
                    continue;
                };
                // The memory changing under the check: a mapping of it
                // changed, or the CPU reads it again otherwise.
                let remapped = crate::um::remapped_since(seq, start, size);
                let again = !remapped && {
                    let mut second = vec![0u8; size];
                    crate::host::copy_mapped(second.as_mut_ptr(), self.memory, size, false);
                    second != *tiled
                };
                let moved = crate::um::card_pages_in(start, size) != note.card_pages;
                if remapped || again {
                    tracing::debug!(
                        memory = format_args!("{start:#x}"),
                        mip,
                        remapped,
                        path = ?note.path,
                        revealed = note.revealed,
                        moved,
                        "VICTORY_GPU_DETILE_VERIFY: the memory changed under the check (a race, not compared)"
                    );
                    return Checked::Raced;
                }
                tracing::error!(
                    swizzle = self.layout.desc.swizzle.0,
                    format,
                    width = self.layout.desc.width,
                    height = self.layout.desc.height,
                    layers = self.layout.desc.depth,
                    element_bytes = n,
                    mips = self.layout.desc.mips,
                    first_tail_mip = self.layout.first_tail_mip,
                    mip,
                    slice,
                    row,
                    offset,
                    in_row,
                    card = got[offset],
                    cpu = expected[offset],
                    differing_bytes = differ,
                    span = last_at + 1 - offset,
                    card_zero = got[offset..=last_at].iter().all(|&b| b == 0),
                    cpu_zero = expected[offset..=last_at].iter().all(|&b| b == 0),
                    memory = format_args!("{start:#x}"),
                    tracked,
                    path = ?note.path,
                    revealed = note.revealed,
                    moved,
                    "VICTORY_GPU_DETILE_VERIFY: the card's detile differs from the CPU's (the memory read the same twice)"
                );
                return if tracked {
                    Checked::Differed
                } else {
                    Checked::DifferedUntracked
                };
            }
            Checked::Same
        })
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn track_resend(resource: This) {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = map.as_ref().and_then(|m| m.get(&(resource as usize))) {
        s.from_recheck
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// [`fingerprint`], and whether every byte it read was zero: memory the
/// title has mapped but not filled yet (a texture's pages are committed,
/// then streamed or decompressed into later). Such a texture is shown
/// black for as long as its host copy keeps those zeros.
pub(crate) fn fingerprint_blank(at: u64, len: u64) -> (u64, bool) {
    {
        let _ = crate::inplace::texture_stamp(at as usize, at.saturating_add(len) as usize);
        crate::inplace::follow_texture(at as usize, at.saturating_add(len) as usize, false);
    }
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    let mut blank = true;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(
                read.as_mut_ptr(),
                (at as usize + from) as *const u8,
                bytes,
                false,
            );
            blank &= all_zero(&read[..bytes]);
            print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    (u64::from_le_bytes(first) | 1, blank)
}

/// The fingerprint [`fingerprint_blank`] takes of memory, of `bytes` read
/// from it already (`full`: their digest, if it is known), and whether what
/// it looks at is all zero.
fn print_of(bytes: &[u8], full: Option<Digest>) -> (u64, bool) {
    const WINDOW: usize = 16 << 10;
    let len = bytes.len();
    let (print, blank) = if len <= 3 * WINDOW {
        (full.unwrap_or_else(|| digest(bytes)).0, all_zero(bytes))
    } else {
        let mut print = 0u128;
        let mut blank = true;
        for from in [0, (len / 2) & !0xfff, len - WINDOW] {
            let window = &bytes[from..from + WINDOW];
            blank &= all_zero(window);
            print = print.rotate_left(37) ^ digest(window).0;
        }
        (print, blank)
    };
    ((print as u64 ^ (print >> 64) as u64) | 1, blank)
}

/// Whether every byte is zero (eight at a time).
fn all_zero(bytes: &[u8]) -> bool {
    let (words, rest) = bytes.as_chunks::<8>();
    words.iter().all(|w| u64::from_ne_bytes(*w) == 0) && rest.iter().all(|&b| b == 0)
}

/// The [`fingerprint`] of `len` bytes that all read zero.
pub(crate) fn blank_print(len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    static ZEROS: [u8; 3 * WINDOW] = [0; 3 * WINDOW];
    let len = len as usize;
    let mut print = 0u128;
    let mut take = |bytes: usize| print = print.rotate_left(37) ^ digest(&ZEROS[..bytes]).0;
    if len <= 3 * WINDOW {
        take(len);
    } else {
        take(WINDOW);
        take(WINDOW);
        take(WINDOW);
    }
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.)
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    compare_source(resource, first).0
}

/// Where the bytes a look is to read lie (address, bytes), their
/// fingerprint and whether they are all zero.
pub(crate) type SourcePrint = ((u64, u64), (u64, bool));

/// Whether the host copy of `resource` was filled from the bytes title
/// memory holds now (its levels from `first` on), and, if so, the
/// fingerprint of those bytes for the looks that follow, from this very
/// read.
pub(crate) fn compare_source(resource: This, first: u32) -> (bool, Option<SourcePrint>) {
    let Some(copy) = crate::resource::made_copy(resource) else {
        return (false, None);
    };
    let Some(crate::resource::Held {
        first: from,
        hash: held,
        ..
    }) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner())
    else {
        return (false, None);
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return (false, None);
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return (false, None);
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return (false, None);
    }
    let size = layout.bytes_from(from) as usize;
    if crate::um::touches_card(memory as usize, size) {
        return (false, None);
    }
    let looked = layout.bytes_from(crate::resource::read_from(layout, first)) as usize;
    with_read(size, |read| {
        let got = crate::host::read_there(memory, read);
        if got == 0 {
            return (false, None);
        }
        let hash = digest(read);
        if hash != held {
            return (false, None);
        }
        let print = (got == size && looked != 0 && looked <= size).then(|| {
            (
                (memory as u64, looked as u64),
                print_of(&read[..looked], (looked == size).then_some(hash)),
            )
        });
        (true, print)
    })
}

/// The fingerprint of the bytes the host copy `view` shows was filled
/// from, if it was filled from the `bytes` at the start of the texture's
/// memory that a look reads and that is known: what the memory has to
/// show for the copy to hold it. (The fingerprint a slot keeps is of the
/// memory when the upload was asked for; the upload reads it later, when
/// its list is submitted or a thread of [`ahead`] gets to it, and the
/// title may write in between and again afterwards: tint palettes it
/// rewrites every few frames came back to the bytes of the asking while
/// the copy had been filled from what lay there in the middle of the
/// rewriting, and no look found anything to do for the rest of the run.)
pub(crate) fn held_print(view: &crate::descriptor::View, bytes: u64) -> Option<u64> {
    let held = (*crate::descriptor::host::shown_copy(view)?
        .holds
        .lock()
        .unwrap_or_else(|e| e.into_inner()))?;
    (held.print != 0 && held.bytes == bytes).then_some(held.print)
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((
        memory as u64,
        layout.bytes_from(crate::resource::read_from(layout, first)),
    ))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.read as u64, !ask || gpu_mapped(s.memory, s.read)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
/// For consumers asking if GPU backing exists, not for validation of a CPU load.
/// A physical VRAM alias can be absent from the CPU working set while resident.
pub(crate) fn gpu_mapped(at: *const u8, len: usize) -> bool {
    (crate::um::resident(at as usize, len)) || committed(at, len)
}

#[track_caller]
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    let _cost = cost(0);
    if len == 0 {
        return true;
    }
    if let Some(there) = crate::um::lazy::there(at as usize, len) {
        return there;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
#[track_caller]
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    if !crate::um::lazy::touches(at, len) {
        return readable_plain(at, len, all);
    }
    let of = at.saturating_add(len - 1) / KERNEL_PAGE - at / KERNEL_PAGE + 1;
    let (mut there, mut done) = (0, 0);
    while done < len {
        let (piece, n) = crate::um::lazy::run(at + done, len - done);
        let pages = (at + done + n - 1) / KERNEL_PAGE - (at + done) / KERNEL_PAGE + 1;
        match piece {
            crate::um::lazy::Piece::Through(_) => there += pages,
            crate::um::lazy::Piece::Hole => {
                if all {
                    return (there, of);
                }
            }
            crate::um::lazy::Piece::Plain => {
                let (found, asked) = readable_plain(at + done, n, all);
                there += found;
                if all && found != asked {
                    return (there, of);
                }
            }
        }
        done += n;
    }
    (there.min(of), of)
}

#[track_caller]
fn readable_plain(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if crate::um::resident(start, len) {
        return len as u64;
    }
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    if let Some(there) = crate::inplace::shown_bytes(start, len) {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    // By 64 KiB block, one page asked of each: the title's memory is mapped in
    // blocks of that size (the console's page), and the answer is a measure of
    // how much of a texture has arrived, not a promise that every byte can be
    // read (the upload reads through the kernel). By page, a texture half there
    // cost a failed kernel read for each of its missing pages, every frame it
    // stayed due: 1,663 textures "uploaded in part" kept the pass over the
    // heap's views at 90-160 ms a frame (run 81).
    const BLOCK: usize = 64 << 10;
    let mut there = 0u64;
    let mut block = start & !(BLOCK - 1);
    while block < end {
        let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
        if readable(lo, 1, true).0 == 1 {
            there += (hi - lo) as u64;
        }
        block = block.saturating_add(BLOCK);
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first)
        .max(level0)
        .min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let named = (
        resource as usize,
        d.Width,
        d.Height,
        d.DepthOrArraySize,
        d.Format.0,
    );
    // With `VICTORY_GPU_DETILE=1` the buffer is made when something first
    // needs it (`Staging::staging_buffer`): a texture the card fills may
    // never.
    let buffer = std::sync::OnceLock::new();
    if !crate::detile::on() {
        let _ = buffer.set(stage(total, named)?);
        STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    }
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let s = Arc::new(Staging {
        buffer,
        named,
        from_recheck: Default::default(),
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(PICKING.get().is_some()),
        bytes: total,
        shape: desc.shape(),
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        dirty_levels: std::sync::atomic::AtomicU32::new(u32::MAX),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        card: std::sync::atomic::AtomicBool::new(false),
        card_asked: std::sync::atomic::AtomicU64::new(0),
        card_refill: std::sync::atomic::AtomicU8::new(0),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod card_fill_tests {
    use super::{AUDIT_FRAMES, Audit, Digest, Last, Level, Track, card_asked, card_asked_of};

    /// The card's audit of a guarded fill: every `AUDIT_FRAMES` frames where
    /// all views are guarded, every frame where not (the CPU hashed those at
    /// every check); the version kept; a probe asked for ahead of the fill,
    /// failed at once where the card has no probe (here: no card), which
    /// sends the texture the CPU's way at its next check. And an audited
    /// host copy is no first fill any more.
    #[test]
    fn an_audit_goes_by_the_stamp_and_fails_without_a_card() {
        let sealed = Audit::new(0x1_0000, 4096, 9, Some((7, true)));
        assert_eq!((sealed.every, sealed.version), (AUDIT_FRAMES, Some(7)));
        assert!(sealed.held.is_none());
        assert!(matches!(
            sealed.probe.as_ref().map(|p| p.outcome()),
            Some(crate::detile::Probed::Failed)
        ));
        let open = Audit::new(0x1_0000, 4096, 9, Some((7, false)));
        assert_eq!(open.every, 1);
        let unknown = Audit::new(0x1_0000, 4096, 9, None);
        assert_eq!((unknown.every, unknown.version), (1, None));
        let audited = Last {
            asked: 9,
            unhashed: true,
            audit: Some(sealed),
            ..Last::default()
        };
        assert!(!audited.untouched());
    }

    /// The asking a fill by the card went by, and what it was asked of,
    /// come back as they went in, also at the largest asking numbers.
    #[test]
    fn a_fills_asking_and_track_come_back() {
        for track in [Track::Watched, Track::Guarded, Track::Picked] {
            for asked in [0, 1, 77, (1 << 62) - 1] {
                assert_eq!(card_asked_of(card_asked(asked, track)), (asked, track));
            }
        }
    }

    /// What each fill by the card leaves is no first fill any more: the
    /// next refresh checks it (or, picked by index, leaves it), and never
    /// fills it again as a first fill.
    #[test]
    fn a_fill_by_the_card_is_no_first_fill_after() {
        assert!(Last::default().untouched());
        // Picked by index.
        let picked = Last {
            unhashed: true,
            ..Last::default()
        };
        assert!(!picked.untouched());
        assert!(
            picked.hash.is_some() || picked.unhashed,
            "not checked again"
        );
        // Write-watched and guarded-whole: the asking.
        let watched = Last {
            asked: 5,
            unhashed: true,
            ..Last::default()
        };
        assert!(!watched.untouched());
        // Guarded level by level: the stamps.
        let levels = Last {
            asked: 5,
            unhashed: true,
            levels: vec![
                Level {
                    version: 3,
                    hash: None,
                    checked: 10,
                    blind: false,
                    card: true,
                };
                2
            ],
            ..Last::default()
        };
        assert!(!levels.untouched());
        // A CPU fill.
        let cpu = Last {
            hash: Some(Digest(1)),
            ..Last::default()
        };
        assert!(!cpu.untouched());
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| {
                assert!(bytes.iter().all(|&b| b == 0x77))
            });
            let base =
                VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(
                VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE),
                base.cast()
            );
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(
                VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT),
                0
            );
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [
                3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0,
            ];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(
                size >= row * height as usize,
                "the layout holds every texel"
            );
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(
                    std::ptr::null(),
                    (pages + 1) * 4096,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                )
                .cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(
                    VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE),
                    base.cast()
                );
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(
                        direct[y * pitch..][..row].iter().any(|&b| b != 0xee),
                        "row {y} written"
                    );
                    assert!(
                        direct[y * pitch + row..(y + 1) * pitch]
                            .iter()
                            .all(|&b| b == 0xee),
                        "nothing past row {y}"
                    );
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

#[cfg(test)]
mod prelude_upload_tests {
    use super::claim_upload;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);

        // Frame 1: first upload runs after refresh() detiled into staging.
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        // Second list in the same submission skips redundant copy.
        assert_eq!(claim_upload(&uploaded, &dirty), None);

        // Frame 2: texture unchanged — refresh() does not detile, prelude skips.
        assert_eq!(claim_upload(&uploaded, &dirty), None);

        // Frame 3: texture changed — refresh()/detile() runs BEFORE claim_upload,
        // so upload is claimed on the exact same frame (0 frames late).
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));

        // Frame 4: consecutive change (e.g. refresh_front() on every frame)
        // must also upload immediately, never alternating upload/skip.
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
    }

    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let ring: [(AtomicBool, AtomicBool); 3] =
            std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut gpu_frame = [0u32; 3];

        // 12 decoded frames cycling through the 3-buffer ring (like Bink intro),
        // with frame 5 repeated once to exercise the clean-frame transition.
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false), // held frame: unchanged
            (2, 6, true),
            (0, 7, true),
            (1, 8, true), // immediately after held frame: must NOT be stale!
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];

        for (slot, video_frame, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                gpu_frame[slot] = video_frame;
            }
            assert_eq!(
                gpu_frame[slot], video_frame,
                "slot {slot} displayed stale frame {} instead of {video_frame}",
                gpu_frame[slot]
            );
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(
        device: &ID3D12Device,
        kind: D3D12_HEAP_TYPE,
        flags: D3D12_HEAP_FLAGS,
        desc: &D3D12_RESOURCE_DESC,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
            D3D12_RESOURCE_STATE_GENERIC_READ
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }
            .expect("committed");
        out.unwrap()
    }

    fn timed(
        what: &str,
        n: usize,
        threads: usize,
        make: &(dyn Fn(usize) -> ID3D12Resource + Sync),
    ) {
        let began = crate::clock::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!(
            "{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each",
            took * 1e3 / n as f64
        );
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [
            ("350 KB, all there", 6, 6),
            ("22 MB, all there", 350, 350),
            ("22 MB, 1 MB there", 350, 16),
        ] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(
                        std::ptr::null(),
                        blocks * BLOCK,
                        MEM_RESERVE,
                        PAGE_READWRITE,
                    );
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = crate::clock::Instant::now();
                for _ in 0..N {
                    assert_eq!(
                        super::mapped_bytes(at as *const u8, blocks * BLOCK),
                        (there * BLOCK) as u64
                    );
                }
                println!(
                    "{name}, {how}: {:.1} us a look",
                    began.elapsed().as_secs_f64() * 1e6 / f64::from(N)
                );
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let desc = [
            3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0,
        ];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe {
            desc.as_ptr()
                .cast::<crate::resource::ResourceDesc>()
                .read_unaligned()
        };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0]
            .layout
            .clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb =
            |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = crate::clock::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout
                    .detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len)
                    .unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || {
            up[..size].copy_from_slice(&title)
        });
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(NO_BUFFERING)
                .open(file)
                .unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (
                texture(size),
                buffer(u64::from(size * size) * 4 / 3 + 65536),
            );
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| {
                    committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t)
                });
                timed("texture committed not zeroed", N, threads, &|_| {
                    committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t)
                });
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed(
                    "staging committed and mapped",
                    N,
                    threads,
                    &mapped(D3D12_HEAP_FLAG_NONE),
                );
                timed(
                    "staging committed and mapped, not zeroed",
                    N,
                    threads,
                    &mapped(not_zeroed),
                );
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe {
                    device.CreatePlacedResource(
                        &heaps[i / per_heap],
                        at,
                        &t,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut out,
                    )
                }
                .expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}
