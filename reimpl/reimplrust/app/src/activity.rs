//! How long the user has worked in the harness, for the page's timer. Each page sends a ping while the
//! user does something there (a key, a click, a tap, a scroll), at most every PING; the server stamps
//! it with its own clock, in milliseconds since 1970, and appends it to ROOT/activity.jsonl, {at} a
//! line, the timer's only record, which a hand may edit. Time worked is read from the pings alone,
//! never counted by a clock that runs: each ping counts until the next, at most WINDOW, so steady work
//! counts whole, a pause longer than WINDOW counts WINDOW, and pings from two pages at once count once
//! (stretches). The page splits the stretches at its local midnights, so a day is the user's own,
//! however long the clocks make it.

use connectome::{json, obj};
use std::{fs::{self, OpenOptions}, io::Write, path::{Path, PathBuf}, sync::Mutex, time::{SystemTime, UNIX_EPOCH}};

/// How long a ping counts at most, in milliseconds: a pause longer than this isn't work.
pub const WINDOW: u64 = 2 * 60 * 1000;

/// Where the pings are.
pub fn path(root: &Path) -> PathBuf { root.join("activity.jsonl") }

/// The pings as last read, and the file they were read from as it then was (its path, size and time
/// modified): read again whenever it isn't so now (a hand edit).
static READ: Mutex<Option<(Seen, Vec<u64>)>> = Mutex::new(None);

/// A file as it is: its path, size and time modified.
type Seen = (PathBuf, u64, Option<SystemTime>);

fn seen(path: &Path) -> Seen {
    let meta = fs::metadata(path).ok();
    (path.to_path_buf(), meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()))
}

/// Now by the server's clock, in milliseconds since 1970, as pings are stamped.
pub fn ping_time() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }

/// A ping, stamped now, appended; when, in milliseconds since 1970.
pub fn ping(root: &Path) -> Result<u64, String> {
    let at = ping_time();
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let path = path(root);
    let before = seen(&path);
    let mut file = OpenOptions::new().create(true).append(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(format!("{}\n", json::to_string(&obj! {"at" => at})).as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?; // one write: a line is never half there
    if let Some((was, pings)) = read.as_mut() && *was == before { // the server's view was whole: it goes on with this one
        pings.push(at);
        *was = seen(&path);
    }
    Ok(at)
}

/// Every ping, in the order of the file (each line's `at`; a line that has none passes).
fn pings(root: &Path) -> Vec<u64> {
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let path = path(root);
    let now = seen(&path);
    if read.as_ref().is_none_or(|(was, _)| *was != now) {
        let text = fs::read(&path).unwrap_or_default();
        let lines = text.split(|&b| b == b'\n').filter_map(|line| json::parse(line).ok()?["at"].as_u64());
        *read = Some((now, lines.collect()));
    }
    read.as_ref().map(|(_, pings)| pings.clone()).unwrap_or_default()
}

/// The stretches the user worked, [start, end) in milliseconds, in order, apart by more than WINDOW:
/// each ping counts until the next, at most WINDOW, and until `now` at most (a ping counts as it's
/// passed, not ahead). Pings in any order, and twice, count once.
pub fn stretches(mut pings: Vec<u64>, now: u64) -> Vec<(u64, u64)> {
    pings.sort_unstable();
    pings.dedup();
    let mut found: Vec<(u64, u64)> = vec![];
    for at in pings.into_iter().filter(|&at| at <= now) {
        let end = (at + WINDOW).min(now);
        match found.last_mut() {
            Some(last) if at <= last.1 => last.1 = last.1.max(end),
            _ => found.push((at, end)),
        }
    }
    found
}

/// The stretches in [from, to), cut to it.
pub fn between(root: &Path, from: u64, to: u64, now: u64) -> Vec<(u64, u64)> {
    if from >= to { return vec![] }
    stretches(pings(root), now).into_iter().filter(|&(start, end)| end > from && start < to).map(|(start, end)| (start.max(from), end.min(to))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: u64 = 60 * 1000;

    fn total(s: &[(u64, u64)]) -> u64 { s.iter().map(|(a, b)| b - a).sum() }

    #[test]
    fn each_ping_counts_until_the_next_at_most_the_window() {
        // the user's example: 12:45, 12:46 and 12:49 count 1 + 2 + 2 = 5 minutes at a window of 2 (1 + 1 + 1 at a window of 1)
        let at = |m: u64| m * MIN;
        assert_eq!(stretches(vec![at(45), at(46), at(49)], at(100)), [(at(45), at(48)), (at(49), at(51))]);
        assert_eq!(total(&stretches(vec![at(45), at(46), at(49)], at(100))), 5 * MIN);
        // steady pings every 15 s for 10 minutes count the 10 minutes and the window after the last
        let steady: Vec<u64> = (0..=40).map(|i| i * 15_000).collect();
        assert_eq!(stretches(steady, at(100)), [(0, 10 * MIN + WINDOW)]);
        // a pause of exactly the window joins; longer splits
        assert_eq!(stretches(vec![0, WINDOW], at(100)), [(0, 2 * WINDOW)]);
        assert_eq!(stretches(vec![0, WINDOW + 1], at(100)), [(0, WINDOW), (WINDOW + 1, 2 * WINDOW + 1)]);
        // two pages at once, and pings out of order, count once
        assert_eq!(stretches(vec![30_000, 0, 30_000, 0, 15_000], at(100)), [(0, 30_000 + WINDOW)]);
        // the last stretch runs until now, not past it; a ping after now (a clock set back) waits
        assert_eq!(stretches(vec![0, 15_000], 20_000), [(0, 20_000)]);
        assert_eq!(stretches(vec![0, 50_000], 20_000), [(0, 20_000)]);
        assert!(stretches(vec![], 20_000).is_empty());
    }

    #[test]
    fn the_log_is_read_again_after_a_hand_edit_and_cut_to_a_range() {
        let root = std::env::temp_dir().join(format!("connectome-activity-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(path(&root), "{\"at\":0}\n{\"at\":60000}\nnot json\n{\"at\":600000}\n").unwrap();
        assert_eq!(between(&root, 0, u64::MAX, 10 * MIN), [(0, 3 * MIN), (10 * MIN, 10 * MIN)]);
        assert_eq!(between(&root, 0, u64::MAX, 20 * MIN), [(0, 3 * MIN), (10 * MIN, 12 * MIN)]);
        assert_eq!(between(&root, MIN, 11 * MIN, 20 * MIN), [(MIN, 3 * MIN), (10 * MIN, 11 * MIN)]); // cut to the range
        assert!(between(&root, 2 * MIN, MIN, 20 * MIN).is_empty() && between(&root, MIN, MIN, 20 * MIN).is_empty()); // a range backward or empty
        let now = ping(&root).unwrap();
        assert_eq!(between(&root, now, u64::MAX, now + MIN), [(now, now + MIN)]);
        fs::write(path(&root), "{\"at\":0}\n").unwrap(); // edited by hand: read again
        assert_eq!(between(&root, 0, u64::MAX, now), [(0, WINDOW)]);
        fs::remove_dir_all(&root).unwrap();
    }
}
