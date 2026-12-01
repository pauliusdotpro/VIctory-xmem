//! Instructions the console's CPU (Zen 2) has and an Intel PC's lacks, emulated: the title's
//! code raises STATUS_ILLEGAL_INSTRUCTION on them (the title zeroes memory with a `clzero` loop at
//! its first frames), and the vectored handler steps over them here.
//!
//! Ported from XCL (github.com/ivall/xcl, GPL-2.0-only): `insn.rs` (decoder, as
//! `console_insn_decode.rs`, unchanged) and `eh.rs` `emulate_console_only`.
//!
//! Some are replaced at their first fault, so that the next run does not fault: the waits by
//! waits that do not wait, `clwb` by NOPs, a `clzero` loop and an `extrq` / `insertq` with
//! immediates by a jump to code that does the same without them (`VICTORY_PATCH_SSE4A=0`
//! leaves SSE4a to the emulation). The SSE4a replacement is after RankySlim's
//! VIctory-Intel-RDNA4-Patches (`01-intel-sse4a.patch`), the code it jumps to after
//! ToLIManl's VIctory-Hydra (commit 8321f5f).

#[path = "console_insn_decode.rs"]
mod decode;
#[path = "console_insn_stub.rs"]
mod stub;

use decode::ConsoleOnly;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const CONTINUE_EXECUTION: i32 = -1;

/// Answers a remembered region gives before Windows is asked about it again: one freed or
/// protected meanwhile is forgotten then.
const ANSWERS: u32 = 4096;

thread_local! {
    /// The regions Windows last said are committed and writable (start, end), newest first,
    /// and the answers they gave since they were emptied.
    static WRITABLE: Cell<([(usize, usize); 4], u32)> = const { Cell::new(([(0, 0); 4], 0)) };
    /// Faulting addresses and the code bytes found readable there, newest first.
    static CODE: Cell<[(usize, usize); 8]> = const { Cell::new([(0, 0); 8]) };
}

/// Instructions emulated, the times Windows was asked about memory for them, and the bytes
/// `clzero` loops zeroed, since the start.
static EMULATED: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(what: ConsoleOnly) -> Option<[u8; 3]> {
    match what {
        ConsoleOnly::Monitorx => Some([0x0f, 0x1f, 0x00]),
        ConsoleOnly::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The `clzero` loop of 12 bytes at `at` with plain stores, as code at `stub`: every register
/// and the flags come out as the loop leaves them. `cmp` is its `cmp rax, reg` (3 bytes, the
/// register not `rax`), `None` for another form. (The scratch register is saved on the stack
/// and back before the compare, whose register it may be.)
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c)
        || cmp[1] != 0x39
        || cmp[2] & 0xc7 != 0xc0
        || (cmp[0] == 0x48 && cmp[2] == 0xc0)
    {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// Room for [`clzero_stub`]s near the title's code: where it is and the bytes used.
static STUBS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);
pub(crate) const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
pub(crate) fn near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            // SAFETY: reserves free memory at that address or fails.
            let got = unsafe {
                VirtualAlloc(
                    place as *const _,
                    STUBS_LEN,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as usize;
            (got != 0).then_some(got)
        })
}

/// Replaces the `clzero` loop at `at`, whose 12 bytes are `code`: whether it did.
///
/// No thread is ever inside the loop's other instructions (the emulation does the whole loop
/// in one), so the five bytes of the jump may take the place of two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if was_replaced(at) {
        // (Another thread's fault at the same place replaced it meanwhile.)
        return true;
    }
    if stubs.is_none() {
        *stubs = near(at).map(|place| (place, 0));
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let stub = *place + *used;
    let (Some(body), Some(jump)) = (clzero_stub(at, stub, [x, y, z]), jump(at, stub)) else {
        return false;
    };
    if *used + body.len() > STUBS_LEN || (at & 15) + 5 > 16 {
        return false;
    }
    // SAFETY: inside the memory made for it, which nothing runs yet; then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        *used += body.len().next_multiple_of(16);
        patch(at, [a, b, c, d, e], jump)
    }
}

/// Whether an `extrq` or `insertq` with immediates is replaced the first time it faults by a
/// jump to the same in SSE2 ([`stub::sse4a_stub`]): another fork measured 3,440 exceptions a
/// second at one `extrq` of the title's on an i7-13700KF, each a trip into Windows and back.
/// On by default; `VICTORY_PATCH_SSE4A=0` emulates each one every time.
fn patches_sse4a() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_SSE4A").is_none_or(|v| v != "0"))
}

/// Whether [`near`] found no room for SSE4a stubs: not asked again at every fault.
static NO_ROOM: AtomicBool = AtomicBool::new(false);

/// Replaces the SSE4a instruction at `at`, `len` bytes that begin with `code`, by a jump to a
/// [`stub::sse4a_stub`] for `what`: whether it did (or another thread's fault did meanwhile).
///
/// No thread is ever inside the instruction (each run faults at its first byte and the
/// emulation steps over all of it) and no jump goes into it, so the jump's five bytes take the
/// place of its first five, the rest are never run, and the stub comes back to `at + len`: the
/// next instruction is left as it was. The forms with immediates are 6 to 7 bytes (more with
/// prefixes); one shorter is not replaced, nor one whose first five bytes cross a page.
///
/// # Safety
/// `at` is in the title's code, which stays mapped, and holds that instruction.
unsafe fn patch_sse4a(at: usize, code: &[u8], len: usize, what: stub::Sse4a) -> bool {
    let &[a, b, c, d, e, ..] = code else {
        return false;
    };
    if len < 5 || (at & 0xfff) + 5 > 0x1000 {
        return false;
    }
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if was_replaced(at) {
        // (Another thread's fault at the same place replaced it meanwhile.)
        return true;
    }
    if stubs.is_none() {
        if NO_ROOM.load(Relaxed) {
            return false;
        }
        *stubs = near(at).map(|place| (place, 0));
        if stubs.is_none() {
            NO_ROOM.store(true, Relaxed);
        }
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let at_stub = *place + *used;
    let (Some(body), Some(jump)) = (stub::sse4a_stub(at_stub, at + len, what), jump(at, at_stub))
    else {
        return false;
    };
    if *used + body.len() > STUBS_LEN {
        return false;
    }
    // SAFETY: inside the memory made for it, which nothing runs yet; then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), at_stub as *mut u8, body.len());
        // The room is kept only once the title's code jumps to it: a refused store leaves it
        // to the next stub.
        let done = patch_trapped(at, [a, b, c, d, e], jump);
        if done {
            *used += body.len().next_multiple_of(16);
        }
        done
    }
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// The places whose instruction was replaced, with the bytes put there (up to 16) and whether
/// the store is done. A thread can fault on the old instruction while another replaces it: by
/// the time its handler reads the bytes they are the replacement, which is no instruction of
/// ours, and the exception would go on unhandled; or it reads them while the store is under
/// way, and decodes a mix (the old prefix and opcode with the jump's offset as the field's
/// length and index). Such a fault is run again instead: the return from the exception
/// serializes, so the thread then runs the new bytes. A place is noted before its store, so a
/// handler that does not find it noted after reading the bytes read them whole. (After
/// RankySlim's VIctory-Intel-RDNA4-Patches, whose test of eight threads through one `extrq`
/// failed 10 of 10 without the note.)
///
/// A place whose bytes are no longer those (its code unmapped and other code there) is let go
/// and its faults handled as any others, not run again for ever.
static REPLACED: std::sync::Mutex<std::collections::BTreeMap<usize, ([u8; 16], usize, bool)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Notes `at` as about to hold `new`: whether this call noted it (false: noted already, by a
/// store under way or done).
fn replacing(at: usize, new: &[u8]) -> bool {
    let mut places = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    if places.contains_key(&at) {
        return false;
    }
    let len = new.len().min(16);
    let mut bytes = [0; 16];
    bytes[..len].copy_from_slice(&new[..len]);
    places.insert(at, (bytes, len, false));
    true
}

/// The store at `at` is over: done, or refused (the note let go).
fn replaced(at: usize, done: bool) {
    let mut places = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    if done {
        if let Some(place) = places.get_mut(&at) {
            place.2 = true;
        }
    } else {
        places.remove(&at);
    }
}

fn was_replaced(at: usize) -> bool {
    REPLACED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&at)
}

/// For a fault at `at`, asked after its bytes were read: whether to run it again (a store
/// there under way, or done and the bytes still ours). A done place whose bytes are not ours
/// any more is let go.
fn retry(at: usize) -> bool {
    let mut places = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&(new, len, done)) = places.get(&at) else {
        return false;
    };
    if !done {
        return true;
    }
    // SAFETY: read only once `readable` says they are there.
    if readable(at, len)
        && unsafe { std::slice::from_raw_parts(at as *const u8, len) } == &new[..len]
    {
        return true;
    }
    places.remove(&at);
    false
}

/// A privileged-instruction exception at `ctx.Rip`: `CONTINUE_EXECUTION` (run it again) at a
/// place noted in [`REPLACED`], else 0. Windows reads the bytes of an instruction that faults to
/// tell what it is, one at a time, after the processor did: an `extrq` that faulted as it was
/// replaced, read as the old prefix and opcode and the jump's offset bytes, was taken for `66 0F
/// 00 10`, `lldt` (test `sse4a_replaced_while_threads_run_it`, about one run in three hundred).
pub(crate) fn rerun_replaced(ctx: &CONTEXT) -> i32 {
    if retry(ctx.Rip as usize) {
        CONTINUE_EXECUTION
    } else {
        0
    }
}

/// One thread at a time changes code: a second one would take the first one's loosened
/// protection for the page's own.
static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Replaces the bytes at `at`, which are `was`, by `patch`, in one store that other threads
/// see whole: whether they are replaced now (not where they cross 16 aligned bytes, or the page
/// cannot be written).
///
/// # Safety
/// `at` is in code that stays mapped, and `patch` does for it what `was` does.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if (at & 15) + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // Before the store, not after: another thread may read the new bytes as soon as they
        // are there (see [`REPLACED`]). A place noted whose store is then refused still holds
        // what it held, which its handler decodes when run again.
        let noted = replacing(at, &patch);
        // What is there (zeros are replaced by zeros).
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                // (Another thread's fault at the same place: done already.)
                break true;
            }
            let Some(new) = (bytes == was)
                .then(|| with_patch(now, at, &patch))
                .flatten()
            else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, new, SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        if noted {
            replaced(at, done);
        }
        done
    }
}

/// A byte that is an illegal instruction wherever one starts with it (`push es`, which 64-bit
/// mode does not have), whatever follows: put first while the rest of a place is changed.
const TRAP: u8 = 0x06;

/// Replaces the `N` bytes at `at`, which are `was`, by `new`, safe for other threads that run
/// them meanwhile: whether they are replaced now (or were already).
///
/// Intel does not promise that another processor runs code changed under it whole, even from
/// one store (the SDM's "cross-modifying code": the processor running it is to serialize after
/// the change). So, as Linux's `text_poke_bp` does: the first byte becomes [`TRAP`], one byte,
/// which a processor sees old or new; every processor running the process's threads is made to
/// serialize (`FlushProcessWriteBuffers` interrupts them), so none still has the old first
/// byte in hand; the rest is written, which no thread now starts at; they serialize again; and
/// the first byte is written. A thread that reaches the place meanwhile faults on the old
/// instruction or on the trap, and its handler finds the place noted and runs it again
/// ([`REPLACED`], and [`rerun_replaced`] for the faults Windows misreads). Not limited to 16
/// aligned bytes as [`patch`] is, but to one page (one protection).
///
/// # Safety
/// `at` is in code that stays mapped, no thread starts an instruction inside the `N` bytes
/// after the first one, and `new` does for it what `was` does.
unsafe fn patch_trapped<const N: usize>(at: usize, was: [u8; N], new: [u8; N]) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::SeqCst};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::{FlushProcessWriteBuffers, GetCurrentProcess};
    if N == 0 || (at & 0xfff) + N > 0x1000 {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the `N` bytes are mapped code; read as atomics, as other threads may write them.
    let byte = |i: usize| unsafe { &*(at as *const AtomicU8).add(i) };
    let now: [u8; N] = std::array::from_fn(|i| byte(i).load(SeqCst));
    if now == new {
        // (Another thread's fault at the same place: done already.)
        return true;
    }
    if now != was {
        return false;
    }
    let mut old = 0u32;
    // SAFETY: the bytes lie in one page of mapped code, made writable for the stores and put
    // back; no thread starts at any but the first.
    unsafe {
        if VirtualProtect(at as *const _, N, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // Noted before the first store; a note left from code once there is replaced.
        replaced(at, false);
        replacing(at, &new);
        byte(0).store(TRAP, SeqCst);
        FlushProcessWriteBuffers();
        for (i, &b) in new.iter().enumerate().skip(1) {
            byte(i).store(b, SeqCst);
        }
        FlushProcessWriteBuffers();
        byte(0).store(new[0], SeqCst);
        VirtualProtect(at as *const _, N, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, N);
        replaced(at, true);
    }
    true
}

/// Diagnostics: how often each place in the title's code raises one of these exceptions, the
/// busiest logged every five seconds.
#[cfg(feature = "diagnostics")]
mod sites {
    use super::{AtomicU64, Relaxed};
    use std::sync::atomic::AtomicUsize;

    /// Address, what is there (an index into [`NAMES`]), exceptions since the last line.
    static SITES: [(AtomicUsize, AtomicUsize, AtomicU64); 512] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 512];
    const NAMES: [&str; 8] = [
        "other",
        "clwb",
        "monitorx",
        "mwaitx",
        "clzero",
        "clzero loop",
        "rdpru",
        "extrq/insertq",
    ];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static PATCHED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn patched() {
        PATCHED.fetch_add(1, Relaxed);
    }

    pub(super) fn count(at: usize, what: super::ConsoleOnly) {
        use super::ConsoleOnly as C;
        let kind = match what {
            C::Clwb => 1,
            C::Monitorx => 2,
            C::Mwaitx => 3,
            C::Clzero => 4,
            C::ClzeroLoop { .. } => 5,
            C::Rdpru => 6,
            C::Extrq { .. } | C::Insertq { .. } => 7,
            _ => 0,
        };
        let mut i = (at ^ at >> 9) % SITES.len();
        for _ in 0..8 {
            let s = &SITES[i];
            let there =
                s.0.compare_exchange(0, at, Relaxed, Relaxed)
                    .unwrap_or_else(|there| there);
            if there == 0 || there == at {
                s.1.store(kind, Relaxed);
                s.2.fetch_add(1, Relaxed);
                break;
            }
            i = (i + 1) % SITES.len();
        }
        // Now and then: is a line due? Never waited for.
        if let Ok(mut last) = LAST.try_lock() {
            let since = *last.get_or_insert_with(std::time::Instant::now);
            if since.elapsed().as_secs() >= 5 {
                let s = since.elapsed().as_secs_f64();
                *last = Some(std::time::Instant::now());
                drop(last);
                line(s);
            }
        }
    }

    fn line(seconds: f64) {
        let mut all: Vec<(u64, usize, usize)> = SITES
            .iter()
            .map(|s| (s.2.swap(0, Relaxed), s.0.load(Relaxed), s.1.load(Relaxed)))
            .filter(|s| s.0 > 0)
            .collect();
        all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let mut kinds = [0u64; NAMES.len()];
        for s in &all {
            kinds[s.2] += s.0;
        }
        let kinds: Vec<String> = NAMES
            .iter()
            .zip(kinds)
            .filter(|(_, n)| *n > 0)
            .map(|(name, n)| format!("{name} {:.0}", n as f64 / seconds))
            .collect();
        let top: Vec<String> = all
            .iter()
            .take(8)
            .map(|s| format!("{:#x} {} {:.0}", s.1, NAMES[s.2], s.0 as f64 / seconds))
            .collect();
        tracing::info!(
            "console CPU instructions that fault, a second: {}; places replaced so far: {}; the busiest places: {}",
            kinds.join(", "),
            PATCHED.load(Relaxed),
            top.join(", ")
        );
    }
}

fn readable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
        && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

fn writable(va: usize, bytes: usize) -> bool {
    writable_to(va, va + bytes) == Some(va + bytes)
}

/// Where the committed, writable memory that `va` lies in ends, at most `end`; None if `va`
/// is not in such memory. A region found is remembered: a remembered region that was freed or protected since is written all the same
/// for up to [`ANSWERS`] answers: the write then faults inside the handler, which the guard
/// on view memory opens as it does any write, and which is a crash otherwise (as the
/// unchecked single-line emulation behind this one already is).
fn writable_to(va: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery,
    };
    {
        let (regions, answers) = WRITABLE.with(Cell::get);
        if let Some(&(_, to)) = regions.iter().find(|&&(from, to)| from <= va && va < to) {
            let next = if answers >= ANSWERS {
                ([(0, 0); 4], 0)
            } else {
                (regions, answers + 1)
            };
            WRITABLE.with(|w| w.set(next));
            return Some(to.min(end));
        }
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0
    {
        return None;
    }
    let (from, to) = (
        m.BaseAddress as usize,
        m.BaseAddress as usize + m.RegionSize,
    );
    WRITABLE.with(|w| {
        let (mut regions, answers) = w.get();
        regions.rotate_right(1);
        regions[0] = (from, to);
        w.set((regions, answers));
    });
    Some(to.min(end))
}

/// An illegal instruction at `ctx.Rip`: a console-only one is emulated and stepped over
/// (`CONTINUE_EXECUTION`); anything else returns 0 (the crash report and the title's handlers
/// see it).
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip as usize;
    // The same few instructions fault again and again: their bytes are asked about once.
    let known = CODE.with(Cell::get);
    let n = match known.iter().find(|&&(at, n)| at == rip && n > 0) {
        Some(&(_, n)) => n,
        None => {
            if !readable(rip, 1) {
                return 0;
            }
            let n = (1..=16).rev().find(|&n| readable(rip, n)).unwrap_or(0);
            {
                let mut known = known;
                known.rotate_right(1);
                known[0] = (rip, n);
                CODE.with(|c| c.set(known));
            }
            n
        }
    };
    // Read once: another thread may replace them meanwhile, and what is decoded is what is
    // emulated and replaced.
    let mut bytes = [0u8; 16];
    for (i, b) in bytes[..n].iter_mut().enumerate() {
        // SAFETY: `n` bytes at `rip` are readable.
        *b = unsafe { (rip as *const u8).add(i).read_volatile() };
    }
    let code = &bytes[..n];
    let decoded = decode::decode(code);
    // Replaced, or being replaced, since this thread faulted there: the bytes read may be the
    // new ones or a mix, so it runs again (see [`REPLACED`]). Asked after the read, not before.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if retry(rip) {
        return CONTINUE_EXECUTION;
    }
    let Some((what, len)) = decoded else {
        return 0;
    };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> =
        std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock()
        && !seen.contains(&std::mem::discriminant(&what))
    {
        seen.push(std::mem::discriminant(&what));
        if what != ConsoleOnly::Ud2 {
            tracing::warn!(instruction = ?what, at = format_args!("{rip:#x}"), "a console CPU instruction this CPU lacks: emulated (logged once)");
        }
    }
    #[cfg(feature = "diagnostics")]
    if what != ConsoleOnly::Ud2 {
        sites::count(rip, what);
    }
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            // nothing to write back on the PC: patched to NOPs, no exception next time
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mut old = 0u32;
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the instruction's own bytes, made writable for the patch and restored.
            unsafe {
                if VirtualProtect(rip as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) != 0 {
                    // (noted before the store, as [`patch`] does)
                    let noted = replacing(rip, &[0x90; 16][..len.min(16)]);
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    VirtualProtect(rip as *const _, len, old, &mut old);
                    if noted {
                        replaced(rip, true);
                    }
                }
            }
        }
        ConsoleOnly::Monitorx | ConsoleOnly::Mwaitx => {
            // Without a prefix, so 3 bytes: replaced, the next pass does not fault.
            if len == 3
                && let Some(new) = wait_patch(what)
                // SAFETY: the title's code, where the instruction just faulted; both
                // replacements are waits that wait for nothing, as the emulation is.
                && unsafe { patch(rip, [code[0], code[1], code[2]], new) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            std::hint::spin_loop();
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67) the line is at EAX, zero-extended
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if !writable(line, 64) {
                return 0; // the real instruction faults there too
            }
            // SAFETY: the 64-byte line is committed and writable.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            // the whole `clzero; add rax,40h; cmp rax,end; jb` loop at once
            // (and not again: the next time it is plain stores)
            if len == 12
                // SAFETY: the title's code, where the loop's first instruction just faulted.
                && unsafe { patch_clzero(rip, &code[..12]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            let regs: [u64; 16] = [
                ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8,
                ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
            ];
            let end = regs[end_reg as usize & 15] as usize;
            let start = ctx.Rax as usize;
            // A pass zeroes the whole line `rax` is in, wherever in it, and the test comes
            // after it: lines are zeroed past an `end` inside one, and one is for an `end`
            // not above the start. (The bytes from `start` to `end` were, `rax` came out as
            // `end`, and the flags stayed what they were.)
            const MOST: usize = (2 << 30) / 64;
            let wanted = if end > start {
                (end - start).div_ceil(64)
            } else {
                1
            };
            let passes = wanted.min(MOST);
            let first = start & !63;
            let Some(stop) = first.checked_add(passes * 64) else {
                return 0;
            };
            // Region by region: a block may lie across several (the title's pages are
            // mapped one view each), and one answer for all of it was a refusal, after
            // which every 64-byte line took an exception of its own.
            let mut at = first;
            while at < stop {
                let Some(to) = writable_to(at, stop) else {
                    break;
                };
                // SAFETY: committed and writable from `at` to `to`.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                at = to;
            }
            let done = (at - first) / 64;
            if done == 0 {
                return 0;
            }
            ZEROED.fetch_add((done * 64) as u64, Relaxed);
            ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
            if done < wanted {
                // What follows is not writable (or the block is huge): the loop goes on
                // there (the same instruction again), where the real one faults too.
                return CONTINUE_EXECUTION;
            }
            ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS
                | crate::crash::cmp_flags(ctx.Rax, end as u64);
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v) };
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() }
                as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax,
                &mut ctx.Rcx,
                &mut ctx.Rdx,
                &mut ctx.Rbx,
                &mut ctx.Rsp,
                &mut ctx.Rbp,
                &mut ctx.Rsi,
                &mut ctx.Rdi,
                &mut ctx.R8,
                &mut ctx.R9,
                &mut ctx.R10,
                &mut ctx.R11,
                &mut ctx.R12,
                &mut ctx.R13,
                &mut ctx.R14,
                &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one is zeroed, as a Zen 5 does
        ConsoleOnly::Extrq {
            dst,
            src,
            len: field,
            idx,
        } => {
            // With immediates: replaced, the next run does not fault (the register form,
            // whose field is the source register's, stays emulated).
            if src.is_none()
                && patches_sse4a()
                // SAFETY: the title's code, where the instruction just faulted; the stub
                // does what the emulation below does.
                && unsafe {
                    patch_sse4a(
                        rip,
                        code,
                        len,
                        stub::Sse4a::Extrq {
                            xmm: dst,
                            len: field,
                            idx,
                        },
                    )
                }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: the context's XMM registers (CONTEXT_FLOATING_POINT is captured for exceptions).
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (field, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (field, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::extrq(d.Low, field, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq {
            dst,
            src,
            reg,
            len: field,
            idx,
        } => {
            if !reg
                && patches_sse4a()
                // SAFETY: as for `extrq`.
                && unsafe {
                    patch_sse4a(
                        rip,
                        code,
                        len,
                        stub::Sse4a::Insertq {
                            dst,
                            src,
                            len: field,
                            idx,
                        },
                    )
                }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: as above.
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let s = x[src as usize & 15];
            let (field, idx) = if reg {
                (s.High as u8, (s.High >> 8) as u8)
            } else {
                (field, idx)
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::insertq(d.Low, s.Low, field, idx);
            d.High = 0;
        }
    }
    ctx.Rip += len as u64;
    // How often this runs at all (each one is an exception: a trip into Windows and back).
    let emulated = EMULATED.fetch_add(1, Relaxed) + 1;
    if emulated >= 1 << 16 && emulated.is_power_of_two() {
        tracing::info!(
            emulated,
            asked = ASKED.load(Relaxed),
            zeroed_mb = ZEROED.load(Relaxed) >> 20,
            "console CPU instructions emulated so far, the times Windows was asked about memory for them, and what clzero loops zeroed"
        );
    }
    CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_instructions_are_replaced_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([
            1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16,
        ]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(
            new.to_le_bytes(),
            [
                1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16
            ]
        );
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(
            with_patch(word, 0x100e, &[0; 3]).is_none(),
            "crosses into the next sixteen"
        );
    }

    /// `monitorx; mwaitx; ret` in a page of its own: each is replaced at its first fault,
    /// and the page is protected as before.
    #[test]
    fn a_wait_faults_once_and_the_page_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
            PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        // SAFETY: memory of our own, read, written and run within its page.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
            // The first over the end of its aligned eight bytes, as the title's is; and one
            // over the end of its sixteen (at 46), which is left alone.
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(6), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(46), code.len());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old),
                0
            );
            let at = page as usize;
            let mut context: CONTEXT = std::mem::zeroed();
            for rip in [at + 6, at + 9, at + 46] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, rip as u64 + 3);
            }
            {
                let now = std::slice::from_raw_parts(page.add(6), 7);
                assert_eq!(now, [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
                // They run now.
                let run: extern "system" fn() = std::mem::transmute(page.add(6));
                run();
                // A second thread that faulted at the same place meanwhile.
                assert!(patch(at + 6, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]));
                assert!(
                    !patch(at + 46, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]),
                    "crosses its sixteen bytes"
                );
            }
            assert_eq!(
                std::slice::from_raw_parts(page.add(46), 3),
                [0x0f, 0x01, 0xfa]
            );
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// `clzero` loops run as plain stores: the lines they name are zero and no other byte,
    /// and the pointer, the scratch register and the flags come out as from the loop.
    #[test]
    fn a_clzero_loop_becomes_plain_stores() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // Against rdx (rm rax, reg rdx) and against rcx, the scratch register.
        for (cmp, by) in [
            ([0x48, 0x39, 0xd0], 2),
            ([0x48, 0x39, 0xc8], 1),
            ([0x4c, 0x39, 0xc0], 8),
        ] {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(
                    std::ptr::null(),
                    4096,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                ) as usize;
                assert_ne!(page, 0);
                // A function of (start, end): the start in rax, the end in its register, the
                // loop at 16, and what rax became.
                let mut head = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
                match by {
                    1 => head.extend([0x48, 0x89, 0xd1]), // mov rcx, rdx
                    8 => head.extend([0x49, 0x89, 0xd0]), // mov r8, rdx
                    _ => {}
                }
                head.resize(16, 0x90);
                let mut code = head;
                code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
                code.extend(cmp);
                code.extend([0x72, 0xf4]);
                code.push(0xc3);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                // The fault itself: emulated whole, and replaced.
                context.Rip = page as u64 + 16;
                context.Rax = first as u64;
                context.Rdx = first as u64 + 128;
                context.Rcx = context.Rdx;
                context.R8 = context.Rdx;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(
                    (context.Rip, context.Rax),
                    (page as u64 + 28, first as u64 + 128)
                );
                {
                    assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump");
                    block.fill(0xaa);
                    let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                    // From inside a line to inside the third: whole lines, one past the end.
                    assert_eq!(run(first + 8, first + 130), first + 8 + 128);
                    let at = first - base;
                    assert!(block[at..at + 128].iter().all(|&b| b == 0));
                    assert!(
                        block[..at]
                            .iter()
                            .chain(&block[at + 128..])
                            .all(|&b| b == 0xaa)
                    );
                    // An end at the start: one line.
                    block.fill(0xaa);
                    assert_eq!(run(first, first), first + 64);
                    assert!(block[at..at + 64].iter().all(|&b| b == 0) && block[at + 64] == 0xaa);
                }
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        assert!(
            clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(),
            "against rax itself"
        );
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }

    /// Every field length and index byte of both instructions, on registers 0 to 15 (source
    /// and destination the same one too), run: the stub gives the low quadword
    /// `decode::extrq` / `decode::insertq` give and a zero high one, and leaves every other XMM
    /// register and the flags as they were. Needs no SSE4a: the stub is SSE2.
    #[test]
    fn sse4a_stubs_give_what_the_emulation_gives() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        /// `movdqu` between xmm(`reg`) and `[base + disp]` (`op` 6F loads, 7F stores; `base`
        /// rcx or rsp).
        fn mem(code: &mut Vec<u8>, op: u8, reg: u8, base: u8, disp: i32) {
            code.push(0xf3);
            if reg >= 8 {
                code.push(0x44);
            }
            code.extend([0x0f, op, 0x80 | (reg & 7) << 3 | base]);
            if base == 4 {
                code.push(0x24);
            }
            code.extend(disp.to_le_bytes());
        }
        // SAFETY: memory of our own, written and run inside it; xmm6 to xmm15, which the
        // caller keeps, are put back.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                8192,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(page, 0);
            let at_stub = page + 4096;
            // fn(rcx: the sixteen registers, in and out; rdx: the flags, in and out)
            let mut code = vec![0x48, 0x81, 0xec, 0xa8, 0, 0, 0]; // sub rsp, 168
            for i in 0..10 {
                mem(&mut code, 0x7f, 6 + i, 4, 16 * i32::from(i));
            }
            for i in 0..16 {
                mem(&mut code, 0x6f, i, 1, 16 * i32::from(i));
            }
            code.extend([0xff, 0x32, 0x9d]); // push qword [rdx]; popfq
            code.extend(jump(page + code.len(), at_stub).unwrap());
            let back = page + code.len();
            code.extend([0x9c, 0x58, 0x48, 0x89, 0x02]); // pushfq; pop rax; mov [rdx], rax
            for i in 0..16 {
                mem(&mut code, 0x7f, i, 1, 16 * i32::from(i));
            }
            for i in 0..10 {
                mem(&mut code, 0x6f, 6 + i, 4, 16 * i32::from(i));
            }
            code.extend([0x48, 0x81, 0xc4, 0xa8, 0, 0, 0, 0xc3]); // add rsp, 168; ret
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let run: extern "system" fn(*mut [u64; 32], *mut u64) = std::mem::transmute(page);
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for len in 0..=255u8 {
                for idx in 0..=255u8 {
                    for insert in [false, true] {
                        let dst = next() as u8 & 15;
                        let src = if next() & 3 == 0 {
                            dst
                        } else {
                            next() as u8 & 15
                        };
                        let what = if insert {
                            stub::Sse4a::Insertq { dst, src, len, idx }
                        } else {
                            stub::Sse4a::Extrq { xmm: dst, len, idx }
                        };
                        let body = stub::sse4a_stub(at_stub, back, what).unwrap();
                        assert!(body.len() <= 96, "{what:?}: {} bytes", body.len());
                        std::ptr::copy_nonoverlapping(
                            body.as_ptr(),
                            at_stub as *mut u8,
                            body.len(),
                        );
                        FlushInstructionCache(GetCurrentProcess(), at_stub as *const _, body.len());
                        let mut regs = [0u64; 32];
                        regs.iter_mut().for_each(|r| *r = next());
                        // Every status flag and none.
                        let given = if next() & 1 == 0 { 0x8d7 } else { 0x2 };
                        let mut flags = given;
                        let mut want = regs;
                        let (d, s) = (2 * dst as usize, 2 * src as usize);
                        want[d] = if insert {
                            decode::insertq(regs[d], regs[s], len, idx)
                        } else {
                            decode::extrq(regs[d], len, idx)
                        };
                        want[d + 1] = 0;
                        run(&mut regs, &mut flags);
                        assert_eq!(regs, want, "{what:?}");
                        assert_eq!(flags & 0xcd5, given & 0xcd5, "the flags, {what:?}");
                    }
                }
            }
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    /// An `extrq` and an `insertq` with immediates are emulated at their first fault and
    /// replaced by jumps to stubs, which then give what the emulation gave; a thread that
    /// faulted on one before it was replaced runs it again.
    #[test]
    fn sse4a_faults_once_then_runs_as_a_stub() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: memory of our own, written and run inside it.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            // fn(rcx) -> rax: movq xmm1, rcx; extrq xmm1, 8, 4 (at 6); movq rax, xmm1; ret
            let ex = [
                0x66, 0x48, 0x0f, 0x6e, 0xc9, 0x66, 0x0f, 0x78, 0xc1, 0x08, 0x04, 0x66, 0x48, 0x0f,
                0x7e, 0xc8, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(ex.as_ptr(), page.add(1), ex.len());
            // fn(rcx, rdx) -> rax: movq xmm10, rcx; movq xmm3, rdx; insertq xmm10, xmm3, 12, 60
            // (at 76, so its first five bytes cross 16 aligned ones; a field past bit 63);
            // movq rax, xmm10; ret
            let ins = [
                0x66, 0x4c, 0x0f, 0x6e, 0xd1, 0x66, 0x48, 0x0f, 0x6e, 0xda, 0xf2, 0x44, 0x0f, 0x78,
                0xd3, 0x0c, 0x3c, 0x66, 0x4c, 0x0f, 0x7e, 0xd0, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(ins.as_ptr(), page.add(66), ins.len());
            let (v, w) = (0xfedc_ba98_7654_3210u64, 0x0123_4567_89ab_cdefu64);
            let mut context: CONTEXT = std::mem::zeroed();
            let x = &mut context.Anonymous.FltSave.XmmRegisters;
            x[1].Low = v;
            x[1].High = 7;
            x[10].Low = v;
            x[3].Low = w;
            for (rip, len) in [(page as usize + 6, 6), (page as usize + 76, 7)] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, (rip + len) as u64);
                if patches_sse4a() {
                    assert_eq!(*(rip as *const u8), 0xe9, "replaced by a jump");
                }
            }
            let x = &context.Anonymous.FltSave.XmmRegisters;
            assert_eq!((x[1].Low, x[1].High), (decode::extrq(v, 8, 4), 0));
            assert_eq!(x[10].Low, decode::insertq(v, w, 12, 60));
            if !patches_sse4a() {
                VirtualFree(page.cast(), 0, MEM_RELEASE);
                return;
            }
            // The instruction after each is left as it was.
            assert_eq!(
                std::slice::from_raw_parts(page.add(12), 5),
                [0x66, 0x48, 0x0f, 0x7e, 0xc8]
            );
            assert_eq!(
                std::slice::from_raw_parts(page.add(83), 5),
                [0x66, 0x4c, 0x0f, 0x7e, 0xd0]
            );
            // A thread that faulted on the old instruction while another replaced it: its
            // handler finds the jump, and the instruction is run again, not reported.
            for rip in [page as usize + 6, page as usize + 76] {
                let mut late: CONTEXT = std::mem::zeroed();
                late.Rip = rip as u64;
                assert_eq!(emulate(&mut late), CONTINUE_EXECUTION);
                assert_eq!(late.Rip, rip as u64, "run again where it faulted");
            }
            // A place never replaced that holds no instruction of ours is still not handled.
            let mut other: CONTEXT = std::mem::zeroed();
            other.Rip = page as u64 + 1;
            assert_eq!(emulate(&mut other), 0);
            let ex: extern "system" fn(u64) -> u64 = std::mem::transmute(page.add(1));
            let ins: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(page.add(66));
            for (a, b) in [
                (v, w),
                (u64::MAX, 0),
                (0, u64::MAX),
                (0x8000_0000_0000_0001, 0xffff),
            ] {
                assert_eq!(ex(a), decode::extrq(a, 8, 4));
                assert_eq!(ins(a, b), decode::insertq(a, b, 12, 60));
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// The forms left to the emulation: those with the field in a register (4 bytes, or 5
    /// with a REX), and one with immediates whose first five bytes cross a page. Each
    /// is emulated as before and its bytes stay as they were.
    #[test]
    fn sse4a_left_to_the_emulation() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let (v, w) = (0xfedc_ba98_7654_3210u64, 0x0123_4567_89ab_cdefu64);
        // (offset, bytes, the destination's low quadword after it)
        let cases: [(usize, &[u8], u64); 4] = [
            // extrq xmm1, xmm2 (the field from xmm2's low quadword: 12 bits from 8)
            (16, &[0x66, 0x0f, 0x79, 0xca], decode::extrq(v, 12, 8)),
            // insertq xmm1, xmm2 (the field from xmm2's high quadword: 12 bits from 8)
            (48, &[0xf2, 0x0f, 0x79, 0xca], decode::insertq(v, w, 12, 8)),
            // insertq xmm9, xmm10 with a REX: 5 bytes, still the register form
            (
                80,
                &[0xf2, 0x45, 0x0f, 0x79, 0xca],
                decode::insertq(v, w, 12, 8),
            ),
            // extrq xmm1, 8, 4 two bytes before the end of the page
            (
                4094,
                &[0x66, 0x0f, 0x78, 0xc1, 0x08, 0x04],
                decode::extrq(v, 8, 4),
            ),
        ];
        // SAFETY: memory of our own, read and written, not run.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                8192,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            for (offset, bytes, want) in cases {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), page.add(offset), bytes.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let x = &mut context.Anonymous.FltSave.XmmRegisters;
                for (d, s) in [(1, 2), (9, 10)] {
                    x[d].Low = v;
                    x[d].High = 5;
                    x[s].Low = if bytes[2] == 0x79 && bytes[0] == 0x66 {
                        0x080c
                    } else {
                        w
                    };
                    x[s].High = 0x080c;
                }
                let rip = page as usize + offset;
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION, "{bytes:02x?}");
                assert_eq!(context.Rip, (rip + bytes.len()) as u64);
                assert_eq!(
                    std::slice::from_raw_parts(rip as *const u8, bytes.len()),
                    bytes,
                    "not replaced"
                );
                let d = if bytes[1] == 0x45 { 9 } else { 1 };
                let x = &context.Anonymous.FltSave.XmmRegisters;
                assert_eq!((x[d].Low, x[d].High), (want, 0), "{bytes:02x?}");
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// Eight threads run one `extrq` at once through a real vectored handler while it is
    /// replaced, at 64 places one after another: none of them may see an unhandled exception
    /// or a wrong result. The faults happen only where the processor lacks SSE4a (Intel's);
    /// with SSE4a the instruction runs as it is, and nothing is replaced. The handler does what
    /// `crash.rs`'s does with these two exceptions.
    #[test]
    fn sse4a_replaced_while_threads_run_it() {
        use windows_sys::Win32::Foundation::{
            EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_PRIV_INSTRUCTION,
        };
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe extern "system" fn handler(ep: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the system's pointers for the exception being dispatched.
            unsafe {
                match (*(*ep).ExceptionRecord).ExceptionCode {
                    EXCEPTION_ILLEGAL_INSTRUCTION => emulate(&mut *(*ep).ContextRecord),
                    EXCEPTION_PRIV_INSTRUCTION => rerun_replaced(&*(*ep).ContextRecord),
                    _ => 0,
                }
            }
        }
        let faults = !std::is_x86_feature_detected!("sse4a");
        // SAFETY: memory of our own, written once and then only run; the handler is removed.
        unsafe {
            // 64 copies of fn(rcx) -> rax: movq xmm1, rcx; extrq xmm1, 24, 8; movq rax, xmm1;
            // ret, 32 bytes apart (the extrq at 7 into its sixteen), and one more replaced
            // first, so that the stubs' memory is there already and the others' faults race
            // their replacement and not the search for it.
            const SITES: usize = 65;
            let page = VirtualAlloc(
                std::ptr::null(),
                SITES * 32,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let ex = [
                0x66, 0x48, 0x0f, 0x6e, 0xc9, 0x66, 0x0f, 0x78, 0xc1, 0x18, 0x08, 0x66, 0x48, 0x0f,
                0x7e, 0xc8, 0xc3,
            ];
            for k in 0..SITES {
                std::ptr::copy_nonoverlapping(ex.as_ptr(), page.add(k * 32 + 2), ex.len());
            }
            let site = |k: usize| -> extern "system" fn(u64) -> u64 {
                std::mem::transmute(page.add(k * 32 + 2))
            };
            let h = AddVectoredExceptionHandler(1, Some(handler));
            assert!(!h.is_null());
            assert_eq!(
                site(0)(0x1234_5678_9abc_def0),
                decode::extrq(0x1234_5678_9abc_def0, 24, 8)
            );
            for k in 1..SITES {
                let start = std::sync::Barrier::new(8);
                let f = site(k);
                std::thread::scope(|s| {
                    for t in 0..8u64 {
                        let start = &start;
                        s.spawn(move || {
                            start.wait();
                            for i in 0..200u64 {
                                let v = (t << 56) ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                                assert_eq!(f(v), decode::extrq(v, 24, 8));
                            }
                        });
                    }
                });
            }
            RemoveVectoredExceptionHandler(h);
            if faults && patches_sse4a() {
                for k in 0..SITES {
                    assert_eq!(*page.add(k * 32 + 7), 0xe9, "site {k} replaced by a jump");
                }
            } else {
                eprintln!("sse4a_replaced_while_threads_run_it: no faults to replace here");
            }
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}
