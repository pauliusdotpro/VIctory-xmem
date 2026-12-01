use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Open,
    Replace,
    Close,
    Empty,
}

fn mode(physical: &Physical, op: &Op) -> Mode {
    match (physical.views.contains_key(&op.at), op.slice.is_some()) {
        (true, true) => Mode::Replace,
        (true, false) => Mode::Close,
        (false, true) => Mode::Open,
        (false, false) => Mode::Empty,
    }
}

fn compatible(first: &Op, next: &Op, n: usize) -> bool {
    first.at.checked_add(n * PAGE) == Some(next.at)
        && match (&first.slice, &next.slice) {
            (Some(a), Some(b)) => {
                Arc::ptr_eq(&a.section, &b.section) && a.index.checked_add(n) == Some(b.index)
            }
            (None, None) => true,
            _ => false,
        }
}

fn run(physical: &mut Physical, ops: &[Op], mode: Mode) -> bool {
    if mode == Mode::Empty {
        return true;
    }
    let base = ops[0].at;
    let len = ops.len() * PAGE;
    if mode != Mode::Open {
        victory_gpu::title_memory_unmapping(base, len);
    }
    let Some(first) = &ops[0].slice else {
        let Some(gone) = victory_gpu::um::lazy::unbind(base, len) else {
            return false;
        };
        for op in ops {
            physical.views.remove(&op.at);
        }
        return gone;
    };
    first.section.settle(base);
    match victory_gpu::um::lazy::bind(first.section.um, (first.index * PAGE) as u64, len, base) {
        Some(true) => {}
        _ => return false,
    }
    for op in ops {
        let s = op.slice.as_ref().unwrap();
        physical.views.insert(op.at, s.clone());
    }
    victory_gpu::title_memory_remapped(base, len);
    for op in ops {
        let s = op.slice.as_ref().unwrap();
        victory_gpu::title_memory_view(
            op.at,
            PAGE,
            s.section.handle as usize,
            (s.index * PAGE) as u64,
        );
    }
    static CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let pages = CALLS[0].fetch_add(ops.len() as u64, Ordering::Relaxed) + ops.len() as u64;
    if mode == Mode::Replace {
        CALLS[2].fetch_add(ops.len() as u64, Ordering::Relaxed);
    }
    let runs = CALLS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if runs.is_power_of_two() {
        tracing::info!(
            pages,
            runs,
            replacements = CALLS[2].load(Ordering::Relaxed),
            "lazy page binding runs"
        );
    }
    true
}

/// Whether a mapping of pages to what they already show is left undone
/// (`VICTORY_REMAP_SKIP=0`: done again, as before). Every binding the
/// driver is given becomes a page-table update of the card's at the next
/// submission, and the title maps pages to what they show very often.
pub(super) fn skip_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REMAP_SKIP").is_none_or(|v| v != "0");
        tracing::info!(on, "remaps to what pages already show are skipped");
        on
    })
}

/// Whether `op` maps at its address the very page shown there now.
fn same(physical: &Physical, op: &Op) -> bool {
    match (&op.slice, physical.views.get(&op.at)) {
        (Some(new), Some(old)) => Arc::ptr_eq(&new.section, &old.section) && new.index == old.index,
        _ => false,
    }
}

/// Whether consecutive pages of one section (a group of [`apply`]) are
/// bound in the driver's table as the ops say, and shown to the card as a
/// new binding would leave them: our views can outlive a binding that
/// failed.
fn bound_already(ops: &[Op]) -> bool {
    let s = ops[0].slice.as_ref().unwrap();
    victory_gpu::um::lazy::shows(
        s.section.um,
        (s.index * PAGE) as u64,
        ops.len() * PAGE,
        ops[0].at,
    )
}

/// Of a group of pages to map in place of others, how many at its front and
/// at its back show already what they are to, by our views and by `bound`;
/// and how many our views said did but `bound` did not. Only the ends: an
/// unchanged stretch inside is bound again with the rest, since leaving it
/// out would take two bindings of the driver for one.
fn unchanged_ends(
    physical: &Physical,
    ops: &[Op],
    bound: impl Fn(&[Op]) -> bool,
) -> (usize, usize, usize) {
    let front = ops.iter().take_while(|op| same(physical, op)).count();
    let back = if front == ops.len() {
        0
    } else {
        ops.iter().rev().take_while(|op| same(physical, op)).count()
    };
    let front_ok = front > 0 && bound(&ops[..front]);
    let back_ok = back > 0 && bound(&ops[ops.len() - back..]);
    let kept = |ok: bool, n: usize| if ok { n } else { 0 };
    (
        kept(front_ok, front),
        kept(back_ok, back),
        kept(!front_ok, front) + kept(!back_ok, back),
    )
}

/// Whether no page of `n` from `base` on is mapped: unmapping them is
/// nothing to do.
pub(super) fn none_mapped(physical: &Physical, base: usize, n: usize) -> bool {
    (0..n).all(|i| !physical.views.contains_key(&(base + i * PAGE)))
}

/// What the title's mappings did, since the last line ([`said`]): pages
/// left as they were, pages mapped in place of others and anew, runs given
/// to the driver, mapping calls left wholly undone and the others, pages
/// our views showed already that the driver's table did not, and unmapping
/// calls of nothing.
static REMAPS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const SKIPPED: usize = 0;
const REBOUND: usize = 1;
const OPENED: usize = 2;
const RUNS: usize = 3;
const CALLS_SKIPPED: usize = 4;
const CALLS_BOUND: usize = 5;
const STALE: usize = 6;
const UNMAPPED_NOTHING: usize = 7;

fn note(what: usize, n: u64) {
    if n != 0 {
        REMAPS[what].fetch_add(n, Ordering::Relaxed);
    }
}

pub(super) fn unmapped_nothing() {
    note(UNMAPPED_NOTHING, 1);
    said();
}

/// Says [`REMAPS`] every 10 s while there is something to say.
fn said() {
    static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
    static DUE: AtomicU64 = AtomicU64::new(10_000);
    let now = START.elapsed().as_millis() as u64;
    let due = DUE.load(Ordering::Relaxed);
    if now < due
        || DUE
            .compare_exchange(due, now + 10_000, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let n: [u64; 8] = std::array::from_fn(|i| REMAPS[i].swap(0, Ordering::Relaxed));
    if n.iter().all(|&n| n == 0) {
        return;
    }
    let remapped = n[SKIPPED] + n[REBOUND];
    tracing::info!(
        skip = skip_on(),
        skipped_pages = n[SKIPPED],
        rebound_pages = n[REBOUND],
        new_pages = n[OPENED],
        identical_percent = if remapped == 0 {
            0
        } else {
            n[SKIPPED] * 100 / remapped
        },
        bind_runs = n[RUNS],
        calls_skipped = n[CALLS_SKIPPED],
        calls_bound = n[CALLS_BOUND],
        stale_pages = n[STALE],
        unmaps_of_nothing = n[UNMAPPED_NOTHING],
        "page remaps in the last 10 s"
    );
}

pub(super) fn apply(physical: &mut Physical, ops: Vec<Op>) -> bool {
    apply_with(physical, ops, skip_on(), bound_already, run)
}

/// [`apply`], with what checks the driver's table and what changes it given.
fn apply_with(
    physical: &mut Physical,
    ops: Vec<Op>,
    skip: bool,
    bound_already: impl Fn(&[Op]) -> bool,
    mut run: impl FnMut(&mut Physical, &[Op], Mode) -> bool,
) -> bool {
    let mut ops = ops.into_iter().peekable();
    let mut ok = true;
    let (mut left, mut bound) = (0, 0);
    while let Some(first) = ops.next() {
        let kind = mode(physical, &first);
        let mut group = vec![first];
        while ops
            .peek()
            .is_some_and(|p| mode(physical, p) == kind && compatible(&group[0], p, group.len()))
        {
            group.push(ops.next().unwrap());
        }
        let (front, back) = if skip && kind == Mode::Replace {
            let (front, back, stale) = unchanged_ends(physical, &group, &bound_already);
            note(STALE, stale as u64);
            (front, back)
        } else {
            (0, 0)
        };
        left += front + back;
        let todo = &group[front..group.len() - back];
        if todo.is_empty() || kind == Mode::Empty {
            continue;
        }
        if matches!(kind, Mode::Open | Mode::Replace) {
            bound += todo.len();
            note(RUNS, 1);
            note(
                if kind == Mode::Open { OPENED } else { REBOUND },
                todo.len() as u64,
            );
        }
        if !run(physical, todo, kind) {
            tracing::warn!(
                at = format_args!("{:#x}", todo[0].at),
                pages = todo.len(),
                "the driver did not map pages in the table"
            );
            ok = false;
        }
    }
    note(SKIPPED, left as u64);
    if bound != 0 {
        note(CALLS_BOUND, 1);
    } else if left != 0 {
        note(CALLS_SKIPPED, 1);
    }
    said();
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: usize = 0x7000_0000_0000;

    fn section(um: u32) -> Arc<Section> {
        Arc::new(Section {
            handle: (UNIFIED_HANDLE | 0xff00 | um as usize) as HANDLE,
            um,
            pages: 16,
            home: Mutex::new(Home {
                window: 0,
                settled: true,
            }),
        })
    }

    fn slice(section: &Arc<Section>, index: usize) -> Slice {
        Slice {
            section: section.clone(),
            index,
        }
    }

    /// Views at `AT` on: page `k` shows `index[k]` of `section`.
    fn mapped(section: &Arc<Section>, index: &[usize]) -> Physical {
        let mut physical = Physical::default();
        for (k, &i) in index.iter().enumerate() {
            physical.views.insert(AT + k * PAGE, slice(section, i));
        }
        physical
    }

    fn maps(section: &Arc<Section>, from: usize, index: &[usize]) -> Vec<Op> {
        index
            .iter()
            .enumerate()
            .map(|(k, &i)| Op::new(AT + (from + k) * PAGE, Some(slice(section, i))))
            .collect()
    }

    /// What `apply` gives the driver, as (first page, pages, mode), with a
    /// table that agrees with the views when `table` says so.
    fn runs(
        physical: &mut Physical,
        ops: Vec<Op>,
        skip: bool,
        table: bool,
    ) -> Vec<(usize, usize, Mode)> {
        let mut done = Vec::new();
        let ok = apply_with(
            physical,
            ops,
            skip,
            |_| table,
            |physical, ops, mode| {
                done.push(((ops[0].at - AT) / PAGE, ops.len(), mode));
                for op in ops {
                    match &op.slice {
                        Some(s) => physical.views.insert(op.at, s.clone()),
                        None => physical.views.remove(&op.at),
                    };
                }
                true
            },
        );
        assert!(ok);
        done
    }

    fn shown(physical: &Physical) -> Vec<(usize, usize, usize)> {
        let mut v: Vec<_> = physical
            .views
            .iter()
            .map(|(&at, s)| ((at - AT) / PAGE, s.section.um as usize, s.index))
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn identical_remap_is_skipped_and_changes_nothing() {
        let s = section(0xfff0);
        let mut physical = mapped(&s, &[3, 4, 5, 6]);
        let before = shown(&physical);
        let count = Arc::strong_count(&s);
        assert!(runs(&mut physical, maps(&s, 0, &[3, 4, 5, 6]), true, true).is_empty());
        // A part of it too.
        assert!(runs(&mut physical, maps(&s, 1, &[4, 5]), true, true).is_empty());
        assert_eq!(shown(&physical), before);
        assert_eq!(Arc::strong_count(&s), count);
        // Switched off: bound again, as before.
        let done = runs(&mut physical, maps(&s, 0, &[3, 4, 5, 6]), false, true);
        assert!(done.len() == 1 && done[0].0 == 0 && done[0].1 == 4 && done[0].2 == Mode::Replace);
        assert_eq!(shown(&physical), before);
    }

    #[test]
    fn a_table_that_disagrees_is_bound_again() {
        let s = section(0xfff1);
        let mut physical = mapped(&s, &[3, 4]);
        let done = runs(&mut physical, maps(&s, 0, &[3, 4]), true, false);
        assert!(done.len() == 1 && done[0].1 == 2 && done[0].2 == Mode::Replace);
    }

    #[test]
    fn different_pages_are_bound() {
        let (s, t) = (section(0xfff2), section(0xfff3));
        // Another page index.
        let mut physical = mapped(&s, &[3, 4]);
        let done = runs(&mut physical, maps(&s, 0, &[4, 5]), true, true);
        assert!(done.len() == 1 && done[0].1 == 2 && done[0].2 == Mode::Replace);
        assert_eq!(shown(&physical), vec![(0, 0xfff2, 4), (1, 0xfff2, 5)]);
        // Another pool, same index.
        let mut physical = mapped(&s, &[3, 4]);
        let done = runs(&mut physical, maps(&t, 0, &[3, 4]), true, true);
        assert!(done.len() == 1 && done[0].1 == 2 && done[0].2 == Mode::Replace);
        assert_eq!(shown(&physical), vec![(0, 0xfff3, 3), (1, 0xfff3, 4)]);
        // Longer than what is mapped: only the new pages are mapped.
        let mut physical = mapped(&s, &[3, 4]);
        let done = runs(&mut physical, maps(&s, 0, &[3, 4, 5]), true, true);
        assert!(done.len() == 1 && done[0] == (2, 1, Mode::Open));
    }

    #[test]
    fn unchanged_ends_are_left_and_the_middle_bound() {
        let s = section(0xfff4);
        // Pages 0, 1 and 4 show what they are to, 2 and 3 not.
        let mut physical = mapped(&s, &[0, 1, 9, 9, 4]);
        let done = runs(&mut physical, maps(&s, 0, &[0, 1, 2, 3, 4]), true, true);
        assert!(done.len() == 1 && done[0] == (2, 2, Mode::Replace));
        assert_eq!(
            shown(&physical),
            (0..5).map(|k| (k, 0xfff4, k)).collect::<Vec<_>>()
        );
        // An unchanged page inside is bound with its neighbours: one run.
        let mut physical = mapped(&s, &[9, 1, 9]);
        let done = runs(&mut physical, maps(&s, 0, &[0, 1, 2]), true, true);
        assert!(done.len() == 1 && done[0] == (0, 3, Mode::Replace));
    }

    #[test]
    fn unmapping_nothing_does_nothing() {
        let s = section(0xfff5);
        let mut physical = mapped(&s, &[0]);
        assert!(none_mapped(&physical, AT + PAGE, 4));
        assert!(!none_mapped(&physical, AT, 1));
        let unmap = (1..5).map(|k| Op::new(AT + k * PAGE, None)).collect();
        assert!(runs(&mut physical, unmap, true, true).is_empty());
        assert_eq!(shown(&physical), vec![(0, 0xfff5, 0)]);
    }
}
