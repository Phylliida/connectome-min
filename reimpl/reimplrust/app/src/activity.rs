//! How long the user has worked in the harness, for the page's timer. Each page sends a ping while the
//! user does something there (a key, mouse movement, a click, a tap, a scroll), at most every PING; the server stamps
//! it with its own clock, in milliseconds since 1970, and appends it to ROOT/activity.jsonl, {at} a
//! line, the timer's only record, which a hand may edit. A ping in a session the user has said isn't
//! coding (its settings' not_coding, as it was when the ping came) is {at, coding: false}. Time worked
//! is read from the pings alone, never counted by a clock that runs: each ping counts until the next of
//! either kind, at most WINDOW, toward its own kind, so steady work counts whole, a pause longer than
//! WINDOW counts WINDOW, a switch between kinds moves the time at once, and pings from two pages at once
//! count once (stretches). The page splits the stretches at its local midnights, so a day is the
//! user's own, however long the clocks make it.
//!
//! The timer can be linked to other harnesses (settings.json's `linked`, by address), the user's on
//! other computers: as the page asks for its time, the server asks each of them for its own pings
//! (GET /api/activity/pings, which never asks further, so harnesses linked both ways don't loop), and
//! the pings of all of them make the stretches together, so time on two computers at once counts once,
//! each stretch saying whose it is. One that doesn't answer is left out, and the page says so; nothing
//! of another's is kept here, so its time is back whole once it answers again. Each harness stamps
//! its pings with its own clock: one whose clock differs from this one's by more than SKEW, the page
//! warns of.

use connectome::{json, obj};
use std::{fs::{self, OpenOptions}, io::Write, path::{Path, PathBuf}, sync::Mutex, time::{Duration, SystemTime, UNIX_EPOCH}};

/// How long a ping counts at most, in milliseconds: a pause longer than this isn't work.
pub const WINDOW: u64 = 2 * 60 * 1000;

/// How long a linked harness has to answer.
const ASKING: Duration = Duration::from_secs(4);

/// The most a linked harness's answer may take: six weeks of pings, every 15 s all day, are some 6 MB.
const ANSWER: u64 = 16 << 20;

/// How far a linked harness's clock may be from this one's, in milliseconds, before the page warns.
pub const SKEW: i64 = 30_000;

/// Where the pings are.
pub fn path(root: &Path) -> PathBuf { root.join("activity.jsonl") }

/// The pings as last read, and the file they were read from as it then was (its path, size and time
/// modified): read again whenever it isn't so now (a hand edit).
static READ: Mutex<Option<(Seen, Vec<Ping>)>> = Mutex::new(None);

/// A ping: when, and whether it was coding.
pub type Ping = (u64, bool);

/// A file as it is: its path, size and time modified.
type Seen = (PathBuf, u64, Option<SystemTime>);

fn seen(path: &Path) -> Seen {
    let meta = fs::metadata(path).ok();
    (path.to_path_buf(), meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()))
}

/// Now by the server's clock, in milliseconds since 1970, as pings are stamped.
pub fn ping_time() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }

/// A ping, stamped now, appended, `coding` or not; when, in milliseconds since 1970.
pub fn ping(root: &Path, coding: bool) -> Result<u64, String> {
    let at = ping_time();
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let path = path(root);
    let before = seen(&path);
    let mut file = OpenOptions::new().create(true).append(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let line = if coding { obj! {"at" => at} } else { obj! {"at" => at, "coding" => false} };
    file.write_all(format!("{}\n", json::to_string(&line)).as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?; // one write: a line is never half there
    if let Some((was, pings)) = read.as_mut() && *was == before { // the server's view was whole: it goes on with this one
        pings.push((at, coding));
        *was = seen(&path);
    }
    Ok(at)
}

/// Every ping, in the order of the file (each line's `at`, and coding unless it says false; a line
/// without `at` passes).
fn pings(root: &Path) -> Vec<Ping> {
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let path = path(root);
    let now = seen(&path);
    if read.as_ref().is_none_or(|(was, _)| *was != now) {
        let text = fs::read(&path).unwrap_or_default();
        let lines = text.split(|&b| b == b'\n').filter_map(|line| json::parse(line).ok()).filter_map(|p| Some((p["at"].as_u64()?, p["coding"] != false)));
        *read = Some((now, lines.collect()));
    }
    read.as_ref().map(|(_, pings)| pings.clone()).unwrap_or_default()
}

/// A stretch: [start, end) in milliseconds, whether it was coding, and whose it is (0 this harness's,
/// then the linked ones' in their order).
pub type Stretch = (u64, u64, bool, usize);

/// The stretches the user worked, in order, from each harness's pings (`by`, this one's first): each
/// ping counts until the next of either kind on any of them, at most WINDOW, and until `now` at most (a
/// ping counts as it's passed, not ahead), toward its own kind and harness; a stretch is a kind's time
/// on one harness without a break. Pings in any order, and twice, count once (two at once, as coding,
/// and as the first harness's).
pub fn stretches(by: &[Vec<Ping>], now: u64) -> Vec<Stretch> {
    let mut pings: Vec<(u64, bool, usize)> = by.iter().enumerate().flat_map(|(whose, pings)| pings.iter().map(move |&(at, coding)| (at, coding, whose))).filter(|p| p.0 <= now).collect();
    pings.sort_unstable_by_key(|&(at, coding, whose)| (at, !coding, whose));
    pings.dedup_by_key(|p| p.0);
    let mut found: Vec<Stretch> = vec![];
    for (i, &(at, coding, whose)) in pings.iter().enumerate() {
        let end = pings.get(i + 1).map_or(now, |next| next.0).min(at + WINDOW).min(now);
        match found.last_mut() {
            Some(last) if last.1 == at && last.2 == coding && last.3 == whose => last.1 = end,
            _ => found.push((at, end, coding, whose)),
        }
    }
    found
}

/// This harness's pings whose time can fall in [from, to): those from WINDOW before it.
pub fn own(root: &Path, from: u64, to: u64) -> Vec<Ping> {
    pings(root).into_iter().filter(|&(at, _)| at >= from.saturating_sub(WINDOW) && at < to).collect()
}

/// The stretches in [from, to), cut to it, of this harness's pings and those of `others`.
pub fn between(root: &Path, others: Vec<Vec<Ping>>, from: u64, to: u64, now: u64) -> Vec<Stretch> {
    if from >= to { return vec![] }
    let by: Vec<Vec<Ping>> = std::iter::once(own(root, from, to)).chain(others).collect();
    stretches(&by, now).into_iter().filter(|s| s.1 > from && s.0 < to).map(|(start, end, coding, whose)| (start.max(from), end.min(to), coding, whose)).collect()
}

/// A linked harness's own pings whose time can fall in [from, to), asked of it at `address`, and how far
/// its clock is ahead of this one's, in milliseconds (less the time the asking took); or why not.
pub fn linked(agent: &ureq::Agent, address: &str, from: u64, to: u64) -> Result<(Vec<Ping>, i64), String> {
    let url = format!("{address}/api/activity/pings?from={from}&to={to}");
    let asked = ping_time();
    let response = agent.get(&url).config().timeout_global(Some(ASKING)).build().call().map_err(|e| e.to_string())?;
    let status = response.status().as_u16();
    let text = response.into_body().with_config().limit(ANSWER).read_to_string().map_err(|e| e.to_string())?;
    if status != 200 { // its reason, if it gives one: a harness refuses a Host other than its --addr
        let why = json::parse(text.as_bytes()).ok().and_then(|v| v["error"].as_str().map(str::to_string));
        return Err(match why {
            Some(why) => format!("it answered HTTP {status}: {why} (link it by the address it was started with, its --addr)"),
            None if status == 404 => "it answered HTTP 404: is it a harness, updated to one with linked timers?".into(),
            None => format!("it answered HTTP {status}"),
        });
    }
    let answer = json::parse(text.as_bytes()).map_err(|_| "its answer isn't a timer's (is it a harness, updated?)".to_string())?;
    let (Some(pings), Some(then)) = (answer["pings"].as_array(), answer["now"].as_u64()) else { return Err("its answer isn't a timer's (is it a harness, updated?)".into()) };
    let pings = pings.iter().filter_map(|p| Some((p[0].as_u64()?, p[1].as_bool().unwrap_or(true)))).collect();
    let answered = ping_time();
    Ok((pings, then as i64 - (asked / 2 + answered / 2) as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: u64 = 60 * 1000;

    fn total(s: &[Stretch]) -> u64 { s.iter().map(|(a, b, _, _)| b - a).sum() }

    /// This harness's coding pings at these times, and the stretches as [start, end) pairs, all coding, all its.
    fn coding(at: &[u64]) -> Vec<Ping> { at.iter().map(|&a| (a, true)).collect() }
    fn worked(stretches: &[(u64, u64)]) -> Vec<Stretch> { stretches.iter().map(|&(a, b)| (a, b, true, 0)).collect() }
    /// Stretches of one harness's pings alone.
    fn alone(pings: Vec<Ping>, now: u64) -> Vec<Stretch> { super::stretches(&[pings], now) }

    #[test]
    fn each_ping_counts_until_the_next_at_most_the_window() {
        // the user's example: 12:45, 12:46 and 12:49 count 1 + 2 + 2 = 5 minutes at a window of 2 (1 + 1 + 1 at a window of 1)
        let at = |m: u64| m * MIN;
        assert_eq!(alone(coding(&[at(45), at(46), at(49)]), at(100)), worked(&[(at(45), at(48)), (at(49), at(51))]));
        assert_eq!(total(&alone(coding(&[at(45), at(46), at(49)]), at(100))), 5 * MIN);
        // steady pings every 15 s for 10 minutes count the 10 minutes and the window after the last
        let steady: Vec<u64> = (0..=40).map(|i| i * 15_000).collect();
        assert_eq!(alone(coding(&steady), at(100)), worked(&[(0, 10 * MIN + WINDOW)]));
        // a pause of exactly the window joins; longer splits
        assert_eq!(alone(coding(&[0, WINDOW]), at(100)), worked(&[(0, 2 * WINDOW)]));
        assert_eq!(alone(coding(&[0, WINDOW + 1]), at(100)), worked(&[(0, WINDOW), (WINDOW + 1, 2 * WINDOW + 1)]));
        // two pages at once, and pings out of order, count once
        assert_eq!(alone(coding(&[30_000, 0, 30_000, 0, 15_000]), at(100)), worked(&[(0, 30_000 + WINDOW)]));
        // the last stretch runs until now, not past it; a ping after now (a clock set back) waits
        assert_eq!(alone(coding(&[0, 15_000]), 20_000), worked(&[(0, 20_000)]));
        assert_eq!(alone(coding(&[0, 50_000]), 20_000), worked(&[(0, 20_000)]));
        assert!(alone(vec![], 20_000).is_empty());
    }

    #[test]
    fn a_ping_counts_toward_its_own_kind_until_the_next_of_either() {
        let at = |m: u64| m * MIN;
        // coding at 0 and 1, then a chat that isn't at 2, 2.25 and 3: coding stops at 2, not at 1 + WINDOW
        let switched = vec![(at(0), true), (at(1), true), (at(2), false), (at(2) + 15_000, false), (at(3), false)];
        assert_eq!(alone(switched, at(100)), [(at(0), at(2), true, 0), (at(2), at(5), false, 0)]);
        // and back: each switch moves the time at once, and the kinds' time adds up to the whole
        let back = vec![(at(0), true), (at(1), false), (at(1) + 30_000, true)];
        let s = alone(back, at(100));
        assert_eq!(s, [(at(0), at(1), true, 0), (at(1), at(1) + 30_000, false, 0), (at(1) + 30_000, at(3) + 30_000, true, 0)]);
        assert_eq!(total(&s), total(&alone(coding(&[at(0), at(1), at(1) + 30_000]), at(100))));
        // a pause longer than the window ends either kind's time at the window
        assert_eq!(alone(vec![(at(0), false), (at(10), true)], at(100)), [(at(0), at(2), false, 0), (at(10), at(12), true, 0)]);
        // two pings at once of both kinds count once, as coding
        assert_eq!(alone(vec![(at(0), false), (at(0), true)], at(100)), [(at(0), at(2), true, 0)]);
    }

    #[test]
    fn linked_harnesses_pings_make_the_stretches_together() {
        let at = |m: u64| m * MIN;
        // here at 0 and 1; there at 1.5 and 2: one run, each ping until the next anywhere, each stretch its harness's
        let s = stretches(&[coding(&[at(0), at(1)]), coding(&[at(1) + 30_000, at(2)])], at(100));
        assert_eq!(s, [(at(0), at(1) + 30_000, true, 0), (at(1) + 30_000, at(4), true, 1)]);
        assert_eq!(total(&s), total(&alone(coding(&[at(0), at(1), at(1) + 30_000, at(2)]), at(100)))); // the same time as one harness's
        // working on both at once counts once, not twice
        let both = stretches(&[coding(&[at(0), at(1), at(2)]), coding(&[at(0) + 5_000, at(1) + 5_000, at(2) + 5_000])], at(100));
        assert_eq!(total(&both), at(4) + 5_000);
        // the same moment on both counts once, as this one's; a harness's not coding stays so
        assert_eq!(stretches(&[coding(&[at(0)]), coding(&[at(0)])], at(100)), [(at(0), at(2), true, 0)]);
        assert_eq!(stretches(&[vec![], vec![(at(0), false)]], at(100)), [(at(0), at(2), false, 1)]);
    }

    #[test]
    fn the_log_is_read_again_after_a_hand_edit_and_cut_to_a_range() {
        let root = std::env::temp_dir().join(format!("connectome-activity-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(path(&root), "{\"at\":0}\n{\"at\":60000}\nnot json\n{\"at\":600000}\n").unwrap();
        assert_eq!(between(&root, vec![], 0, u64::MAX, 10 * MIN), worked(&[(0, 3 * MIN), (10 * MIN, 10 * MIN)]));
        assert_eq!(between(&root, vec![], 0, u64::MAX, 20 * MIN), worked(&[(0, 3 * MIN), (10 * MIN, 12 * MIN)]));
        assert_eq!(between(&root, vec![], MIN, 11 * MIN, 20 * MIN), worked(&[(MIN, 3 * MIN), (10 * MIN, 11 * MIN)])); // cut to the range
        assert!(between(&root, vec![], 2 * MIN, MIN, 20 * MIN).is_empty() && between(&root, vec![], MIN, MIN, 20 * MIN).is_empty()); // a range backward or empty
        // a range's own pings are those that can reach into it, from WINDOW before; a linked harness's cut where it starts
        assert_eq!(own(&root, 3 * MIN, 9 * MIN), [(60_000, true)]);
        assert_eq!(between(&root, vec![vec![(2 * MIN + 30_000, true)]], 2 * MIN, 5 * MIN, 20 * MIN), [(2 * MIN, 2 * MIN + 30_000, true, 0), (2 * MIN + 30_000, 4 * MIN + 30_000, true, 1)]);
        let now = ping(&root, true).unwrap();
        assert_eq!(between(&root, vec![], now, u64::MAX, now + MIN), worked(&[(now, now + MIN)]));
        std::thread::sleep(std::time::Duration::from_millis(2)); // a ping in the same millisecond would count as the coding one
        let later = ping(&root, false).unwrap(); // not coding: written so, and read back so
        assert!(fs::read_to_string(path(&root)).unwrap().ends_with(&format!("{{\"at\":{later},\"coding\":false}}\n")));
        assert_eq!(between(&root, vec![], later, u64::MAX, later + MIN), [(later, later + MIN, false, 0)]);
        fs::write(path(&root), "{\"at\":0}\n").unwrap(); // edited by hand: read again
        assert_eq!(between(&root, vec![], 0, u64::MAX, now), worked(&[(0, WINDOW)]));
        fs::remove_dir_all(&root).unwrap();
    }
}
