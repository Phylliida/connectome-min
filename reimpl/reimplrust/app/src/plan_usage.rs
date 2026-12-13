//! Local estimates from recorded ChatGPT requests, grouped by connection and calling session.
use crate::{App, costs::For, llm::Usage, schedules::now};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{self, BufRead, BufReader, Seek, SeekFrom},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

const WEEK: u64 = 7 * 24 * 3600;

#[derive(Default)]
pub struct Meter {
    pub used: Usage,
    pub chatgpt: Vec<Sample>,
}

impl From<Usage> for Meter {
    fn from(used: Usage) -> Self {
        Self { used, ..Self::default() }
    }
}

impl Meter {
    pub fn add(&mut self, used: Usage) {
        self.used = self.used + used;
    }

    // One memory round may include multiple requests. Record each model and
    // its price at the time of inference, before the worker sums the round.
    pub fn record(&mut self, account: &str, model: &str, usage: Usage) {
        if usage.input + usage.output <= 0. {
            return;
        }
        self.chatgpt.push(Sample {
            at: now(),
            account: account.into(),
            model: model.into(),
            estimated_credits: credits(model, usage),
            usage,
        });
    }
}

#[derive(Serialize, Deserialize)]
pub struct Sample {
    at: u64,
    account: String,
    model: String,
    estimated_credits: Option<f64>,
    usage: Usage,
}

// Personal Standard credit equivalents per million tokens, 2026-12-12.
// https://learn.chatgpt.com/docs/pricing . No API dollar prices or plan percentages.
fn credits(model: &str, u: Usage) -> Option<f64> {
    let (input, cached, output) = match model {
        "gpt-6.3-astra" | "gpt-6.2-astra" => (200., 10., 1000.),
        "gpt-6-astra" | "gpt-6-rosalind-research" => (250., 25., 1250.),
        "gpt-6.2-sol" | "gpt-6.1-sol" => (50., 2.5, 250.),
        "gpt-6.1-terra" => (25., 1.25, 125.),
        "gpt-6-sol" => (50., 5., 250.),
        "gpt-6-luna" => (2.5, 0.25, 12.5),
        "gpt-5.6-sol" | "daybreak-blue" => (125., 12.5, 750.),
        "daybreak-red" => (312.5, 31.25, 1875.),
        "gpt-5.6-terra" => (50., 5., 300.),
        "gpt-5.6-luna" => (5., 0.5, 30.),
        "gpt-5.5-rosalind-research" | "gpt-5.5-rosalind-discovery" => (125., 12.5, 625.),
        _ => return None,
    };
    if !(0.0..=u.input).contains(&u.cached) || u.output < 0. {
        return None;
    }
    Some(((u.input - u.cached) * input + u.cached * cached + u.output * output) / 1_000_000.)
}

#[derive(Default, Serialize)]
struct Totals {
    requests: u64,
    input: f64,
    cached: f64,
    output: f64,
    replies: f64,
    memories: f64,
    search: f64,
    unpriced: u64,
}

impl Totals {
    fn add(&mut self, kind: For, s: &Sample) {
        self.requests += 1;
        self.input += s.usage.input;
        self.cached += s.usage.cached;
        self.output += s.usage.output;
        match (kind, s.estimated_credits) {
            (For::Reply, Some(c)) => self.replies += c,
            (For::Memories, Some(c)) => self.memories += c,
            (For::Search, Some(c)) => self.search += c,
            (_, None) => self.unpriced += 1,
        }
    }
}

#[derive(Deserialize)]
struct Entry {
    #[serde(rename = "for")]
    kind: For,
    #[serde(default)]
    chatgpt: Vec<Sample>,
}

#[derive(Default, Serialize)]
struct Row {
    all: Totals,
    week: Totals,
}

// Cache byte offsets and aggregates, never conversation text or credentials.
// Each fork owns its costs file. Reading only complete lines avoids racing a writer.
#[derive(Default)]
struct Log {
    identity: (u64, u64),
    offset: u64,
    modified: (i64, i64),
    rows: BTreeMap<String, Row>,
    recent: Vec<(For, Sample)>,
    skipped: u64,
}

impl Log {
    fn refresh(&mut self, path: &Path, since: u64) -> io::Result<()> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let identity = (meta.dev(), meta.ino());
        let modified = (meta.mtime(), meta.mtime_nsec());
        if self.identity != identity
            || meta.len() < self.offset
            || (meta.len() == self.offset && self.modified != modified)
        {
            *self = Self { identity, ..Self::default() };
        }
        self.modified = modified;
        if meta.len() > self.offset {
            file.seek(SeekFrom::Start(self.offset))?;
            let mut reader = BufReader::new(file);
            let mut line = Vec::new();
            loop {
                line.clear();
                let n = reader.read_until(b'\n', &mut line)?;
                if line.last() != Some(&b'\n') {
                    break;
                }
                self.offset += n as u64;
                let Ok(entry) = serde_json::from_slice::<Entry>(&line) else {
                    self.skipped += 1;
                    continue;
                };
                for sample in entry.chatgpt {
                    let id = &sample.account;
                    self.rows.entry(id.clone()).or_default().all.add(entry.kind, &sample);
                    if sample.at >= since {
                        self.recent.push((entry.kind, sample))
                    }
                }
            }
        }
        for row in self.rows.values_mut() {
            row.week = Totals::default();
        }
        self.recent.retain(|(kind, sample)| {
            if sample.at < since {
                return false;
            }
            self.rows.get_mut(&sample.account).unwrap().week.add(*kind, sample);
            true
        });
        Ok(())
    }
}

static LOGS: LazyLock<Mutex<HashMap<PathBuf, Log>>> = LazyLock::new(Default::default);

pub fn report(app: &App) -> Result<Value, String> {
    let time = now();
    let settings = app.settings()?;
    let mut accounts = BTreeMap::new();
    for (name, p) in &settings.providers {
        if let Some(a) = &p.chatgpt {
            accounts.insert(a.usage_id(), json!({"provider":name}));
        }
    }
    let mut sessions = Vec::new();
    let mut skipped = 0;
    let mut logs = LOGS.lock().unwrap_or_else(|e| e.into_inner());
    let mut live = HashMap::new();
    for dir in std::fs::read_dir(&app.root).map_err(|e| e.to_string())?.flatten() {
        let Ok(name) = dir.file_name().into_string() else { continue };
        if !crate::api::named(&name) || !dir.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let path = dir.path().join("costs.jsonl");
        if !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
            continue;
        }
        let mut log = logs.remove(&path).unwrap_or_default();
        if log.refresh(&path, time.saturating_sub(WEEK)).is_err() {
            skipped += 1;
            continue;
        }
        skipped += log.skipped;
        for (id, row) in &log.rows {
            sessions.push(json!({"name":name, "account":id, "all":row.all, "week":row.week}));
        }
        live.insert(path, log);
    }
    *logs = live;
    drop(logs);
    Ok(json!({"at":time, "sessions":sessions, "accounts":accounts, "skipped":skipped}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::OpenOptions, io::Write};

    #[test]
    fn cached_input_is_a_subset_and_memory_can_have_a_different_model() {
        let u = Usage { input: 1_000_000., cached: 900_000., output: 10_000., cost: None };
        assert_eq!(credits("gpt-6.2-astra", u), Some(39.));
        assert_eq!(credits("gpt-6.2-sol", u), Some(9.75));
        assert_eq!(credits("unknown", u), None);
        assert_eq!(credits("gpt-6.2-astra", Usage { cached: u.input + 1., ..u }), None);
        let mut meter = Meter::default();
        meter.record("a", "gpt-6.2-astra", u);
        meter.record("a", "gpt-6.2-sol", u);
        meter.record("a", "unknown", u);
        meter.record("a", "unknown", Usage::default());
        let mut t = Totals::default();
        t.add(For::Reply, &meter.chatgpt[0]);
        for sample in &meter.chatgpt[1..] {
            t.add(For::Memories, sample);
        }
        assert_eq!((t.replies, t.memories, t.requests, t.unpriced, t.cached), (39., 9.75, 3, 1, 2_700_000.));
    }

    #[test]
    fn old_logs_partial_lines_and_rolling_expiry_do_not_duplicate_usage() {
        let path = std::env::temp_dir().join(format!("connectome-usage-{}-{}", std::process::id(), now()));
        let mut file = OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        writeln!(file, "{}", json!({"for":"reply","used":{"input":9999}})).unwrap();
        writeln!(file, "broken").unwrap();
        let line = |account, at| {
            json!({"for":"memories","chatgpt":[{
                "at":at, "account":account, "model":"gpt-6.2-sol", "estimated_credits":0.5,
                "usage":{"input":10000,"cached":0,"output":0}
            }]})
            .to_string()
        };
        writeln!(file, "{}", line("a", 10)).unwrap();
        write!(file, "{}", line("a", 20)).unwrap();
        let mut log = Log::default();
        log.refresh(&path, 10).unwrap();
        assert_eq!((log.rows["a"].week.requests, log.skipped), (1, 1));
        writeln!(file).unwrap();
        writeln!(file, "{}", line("b", 30)).unwrap();
        for _ in 0..2 {
            log.refresh(&path, 11).unwrap();
        }
        let a = &log.rows["a"];
        assert_eq!((a.week.requests, a.all.memories), (1, 1.));
        assert_eq!(log.rows["b"].week.memories, 0.5);
        log.refresh(&path, 21).unwrap();
        assert_eq!(log.rows["a"].week.requests, 0);
        file.set_len(0).unwrap();
        log.refresh(&path, 21).unwrap();
        assert!(log.rows.is_empty());
        std::fs::remove_file(path).unwrap();
    }
}
