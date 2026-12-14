//! The settings: JSON files a user may edit, read again at every use, so an edit counts at once, and
//! only this user can read, since settings.json holds the keys. README.md describes their fields:
//! ROOT/settings.json is a Settings, each session's ROOT/NAME/session_settings.json a SessionSettings.

use connectome::{config::Config, json::{sparse, Value}, obj, store::Session};
use itertools::Itertools;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use smart_default::SmartDefault;
use std::{collections::{BTreeMap, BTreeSet}, io::Write, path::{Path, PathBuf}};

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default, skip_serializing_if = "Option::is_none")] pub chatgpt_host: Option<String>,
    pub providers: BTreeMap<String, Provider>,
    // what a new session can start with, by name: a copy of the one chosen, its workspace the page's;
    // the one named default, which stays, when none is
    pub presets: BTreeMap<String, SessionSettings>,
    pub sandbox: Sandbox,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub search: Option<String>, // what web_search asks: a SearXNG server's address, or a ChatGPT account's provider (tools/search.rs)
    #[serde(default)] pub transcription: Transcription,
    // other harnesses whose timers this one's shows with its own, by address, as http://10.0.0.140:3001 (activity.rs)
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub linked: Vec<String>,
}

impl Settings {
    /// What settings.json starts as: a provider named default, Anthropic's API without a key yet, and
    /// a preset named default on it (on the one model it lists) with a window of 210k tokens, 30k of it
    /// the reply's, a prompt that folds past 85k down to 65k, a raw head of 10k, a raw tail of 20k,
    /// chunks of 15k, merges of 3 memories at least, and memories of up to 20k tokens.
    pub fn first() -> Settings {
        let (defaults, base) = (SessionSettings::default(), "https://api.anthropic.com".into());
        let config = Config { summary_participant: "assistant".into(), head_window_tokens: 10000.0, recent_window_tokens: 20000.0, target_chunk_tokens: 15000.0, min_merge_memories: 3, compression_max_tokens: Some(20000.0), ..Config::default() };
        let providers = BTreeMap::from([("default".into(), Provider { base, key: String::new(), models: vec![defaults.model.clone()], command: None, chatgpt: None })]);
        let preset = SessionSettings { window: 210000.0, reserve: 30000.0, fold_above: 85000.0, fold_to: 65000.0, config, ..defaults };
        Settings { chatgpt_host: None, providers, presets: BTreeMap::from([("default".into(), preset)]), sandbox: Sandbox::default(), search: None, transcription: Transcription::default(), linked: vec![] }
    }

    /// The settings as the page sees them: the providers, never a key, only whether there is one; the
    /// presets; the transcription, again only whether it has a key; and the sandbox.
    pub fn shown(&self) -> Value {
        let providers = self.providers.iter().map(|(name, p)| sparse(obj! {"name" => name.as_str(), "base" => p.base.as_str(), "key" => !p.key.is_empty(), "chatgpt" => p.chatgpt.as_ref().map(|a| a.shown()), "models" => p.models.clone(), "command" => p.command.clone()}));
        let transcription = obj! {"key" => !self.transcription.key.is_empty()};
        obj! {"providers" => providers.collect::<Vec<_>>(), "presets" => serde_json::to_value(&self.presets).expect("settings are JSON"), "transcription" => transcription, "sandbox" => serde_json::to_value(&self.sandbox).expect("settings are JSON"), "search" => self.search.clone(), "linked" => self.linked.clone()}
    }

    /// The harnesses the timer is linked to set to what `v` gives (`linked`): addresses starting http://
    /// or https://, a host and maybe a port, each once, in their order (blank ones dropped).
    pub fn linking(&mut self, v: &Value) -> Result<(), String> {
        let mut kept: Vec<String> = vec![];
        for given in v["linked"].as_array().ok_or("the linked harnesses, as a list")? {
            let given = given.as_str().ok_or(format!("a linked harness that isn't an address: {given}"))?.trim().trim_end_matches('/');
            if given.is_empty() || kept.iter().any(|k| k == given) { continue }
            let host = given.strip_prefix("http://").or(given.strip_prefix("https://"));
            if !host.is_some_and(|h| !h.is_empty() && !h.contains(['/', '?', '#', ' '])) {
                return Err(format!("{given}: a harness is its address, as http://10.0.0.140:3001"));
            }
            kept.push(given.into());
        }
        self.linked = kept;
        Ok(())
    }

    /// What web_search asks set to what `v` gives (`search`): a SearXNG server's address, a ChatGPT
    /// account's provider, or null (blank) for nothing.
    pub fn searching(&mut self, v: &Value) -> Result<(), String> {
        let search = v["search"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(s) = &search
            && !s.starts_with("http://") && !s.starts_with("https://") && self.providers.get(s).is_none_or(|p| p.chatgpt.is_none())
        {
            return Err(format!("{s}: search with a SearXNG server, by an address starting http:// or https://, or a ChatGPT account"));
        }
        self.search = search;
        Ok(())
    }

    /// The sandbox's folders set to what `v` gives: `ro` and `rw`, each a list of paths, absolute or from
    /// ~/ (blank ones dropped, each once, in their order), and `network`, if it says.
    pub fn sandbox(&mut self, v: &Value) -> Result<(), String> {
        let paths = |k: &str| -> Result<Vec<String>, String> {
            let mut kept: Vec<String> = vec![];
            for p in v[k].as_array().ok_or(format!("the sandbox's {k} folders, as a list"))? {
                let p = p.as_str().ok_or(format!("a folder in {k} that isn't a path: {p}"))?.trim().trim_end_matches('/');
                if p.is_empty() || kept.iter().any(|k| k == p) { continue }
                if !p.starts_with('/') && !p.starts_with("~/") {
                    return Err(format!("{p}: a folder is an absolute path, or one from ~/"));
                }
                kept.push(p.into());
            }
            Ok(kept)
        };
        let (ro, rw) = (paths("ro")?, paths("rw")?);
        if let Some(both) = ro.iter().find(|p| rw.contains(p)) {
            return Err(format!("{both} is both read-only and read-write"));
        }
        (self.sandbox.ro, self.sandbox.rw) = (ro, rw);
        if let Some(on) = v["network"].as_bool() { self.sandbox.network = on }
        Ok(())
    }

    /// The transcription's API key set to what `v` gives, which mustn't be blank.
    pub fn transcribe(&mut self, v: &Value) -> Result<(), String> {
        let key = v["key"].as_str().map(str::trim).filter(|k| !k.is_empty()).ok_or("a Speechmatics API key")?;
        self.transcription.key = key.into();
        Ok(())
    }

    /// A provider added, or its base URL or key changed, by what `v` gives that isn't blank, and its
    /// models, if `v` lists them, those it lists (each once, in their order); or, if `v` says delete,
    /// deleted, unless a preset is on it (sessions on it then need another).
    pub fn provide(&mut self, v: &Value) -> Result<(), String> {
        let given = |k: &str| v[k].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let name = given("name").ok_or("a provider's name")?;
        if self.providers.get(&name).is_some_and(|p| p.chatgpt.is_some()) {
            return Err("Manage this provider through its ChatGPT account card.".into());
        }
        if v["delete"] == true {
            if let Some((preset, _)) = self.presets.iter().find(|(_, preset)| preset.provider == name) {
                return Err(format!("the preset {preset} is on {name}: put it on another provider first"));
            }
            return self.providers.remove(&name).map(drop).ok_or(format!("no provider {name}"));
        }
        let p = self.providers.entry(name).or_default();
        (p.base, p.key) = (given("base").unwrap_or(std::mem::take(&mut p.base)), given("key").unwrap_or(std::mem::take(&mut p.key)));
        if let Some(models) = v.get("models") {
            let listed = models.as_array().ok_or("a provider's models, a list")?.iter().filter_map(Value::as_str).map(str::trim);
            p.models = listed.filter(|m| !m.is_empty()).unique().map(String::from).collect();
        }
        if p.base.is_empty() && p.command.is_none() { Err("a provider's base URL".into()) } else { Ok(()) }
    }

    /// A preset changed by what `v` sets, as a session's settings change (SessionSettings::tuned); or,
    /// if `v` says which preset it's `from`, made as a copy of that one, with what `v` sets; or, if `v`
    /// says delete, deleted, unless it's default, which a new session starts from when not given another.
    pub fn preset(&mut self, v: &Value) -> Result<(), String> {
        let name = v["name"].as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or("a preset's name")?;
        if v["delete"] == true {
            if name == "default" {
                return Err("the preset default stays: a new session starts from it when not given another".into());
            }
            return self.presets.remove(name).map(drop).ok_or(format!("no preset {name}"));
        }
        let old = match v["from"].as_str() {
            Some(_) if self.presets.contains_key(name) => return Err(format!("there's a preset {name} already")),
            Some(from) => self.presets.get(from).ok_or(format!("no preset {from}"))?,
            None => self.presets.get(name).ok_or(format!("no preset {name}"))?,
        };
        let new = old.tuned(&v["set"], Formed { chunked: false, merged: false }, self)?;
        self.presets.insert(name.into(), new);
        Ok(())
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Provider {
    #[serde(default, skip_serializing_if = "Option::is_none")] pub chatgpt: Option<crate::chatgpt::Account>,
    pub base: String, // e.g. https://api.anthropic.com
    pub key: String,
    #[serde(default)] pub models: Vec<String>, // what the page offers a session on it
    // a Claude Code provider: how to run Claude Code, say ["claude"]; its sessions take their turns in
    // it (claude.rs), and `base` and `key` go unused
    #[serde(default, skip_serializing_if = "Option::is_none")] pub command: Option<Vec<String>>,
}

/// Speechmatics' real-time transcription, which the page's Record button streams the microphone to
/// (transcription.rs): the API `key`, which asks `keys` for one that lasts a minute, the page then
/// opening `url` with that; and `config`, Speechmatics' transcription_config as it is, which the page
/// asks for (by default English, its enhanced model, a label for each speaker, and pieces as they're
/// heard, each finished within 2 s).
#[derive(Clone, Serialize, Deserialize, SmartDefault)]
#[serde(default)]
pub struct Transcription {
    pub key: String,
    #[default("wss://global.rt.speechmatics.com/v2")] pub url: String,
    #[default("https://mp.speechmatics.com/v1/jwts?type=rt")] pub keys: String,
    #[default(obj! {"language" => "en", "model" => "enhanced", "diarization" => "speaker", "enable_partials" => true, "max_delay" => 2})] pub config: Value,
}

/// What a sandboxed command sees besides its workspace: the paths in `ro` that exist, read-only, and
/// in `rw`, read-write (a leading ~/ is the home directory); and the network, if `network`.
#[derive(Clone, Serialize, Deserialize, SmartDefault)]
pub struct Sandbox {
    #[default(["/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc", "/nix", "/run", "/sys"].map(String::from).into())] pub ro: Vec<String>,
    #[default(vec!["/tmp".into()])] pub rw: Vec<String>,
    #[default(true)] pub network: bool,
}

/// A session's settings, or a preset's: a new session's start as a copy of one of settings.json's
/// presets.
#[derive(Clone, Serialize, Deserialize, SmartDefault)]
pub struct SessionSettings {
    #[default("default")] pub provider: String,
    #[default("claude-sonnet-5-5")] pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub reasoning_effort: Option<String>,
    pub workspace: Option<PathBuf>,
    #[default(cfg!(target_os = "linux"))] pub sandbox: bool, // where bubblewrap runs
    // whether the model can ask the user questions: ask_user (tools/ask.rs), or Claude Code's AskUserQuestion
    #[default(true)] #[serde(default = "on")] pub questions: bool,
    // whether the model takes images: read_image (tools/image.rs), off since an image fails every request to a model that doesn't
    #[serde(default)] pub images: bool,
    // whether its provider's server is asked to build a request's cache from pieces of cached conversations
    // (KV-SPLICE.md), as the Kimi-K3 server can: before a request a fold changed and before each memory request
    // that recalls a memory (work.rs: splice); off, since a server without it fails each such call (harmlessly)
    #[serde(default)] pub splice: bool,
    // whether the model can read its own logs (its directory, and a fork's parents'), read-only in its sandbox (context.rs: readable)
    #[serde(default)] pub logs: bool,
    // whether it has a schedule: a crontab it edits, whose lines' messages come to it at their times (schedules.rs)
    #[serde(default)] pub schedule: bool,
    // whether its job tools work (run_job, jobs, stop_job: jobs.rs): declared in every session, failing while this is off; Claude Code's always work
    #[serde(default)] pub jobs: bool,
    // whether the user's time in it isn't coding: their pings here count apart from the timer's (activity.rs), from when it's set on
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub not_coding: bool,
    // whether its shell commands are checked before they run, a risky one asking first and a destructive one refused (guard.rs)
    #[default(true)] #[serde(default = "on")] pub guard: bool,
    pub allow: BTreeSet<String>,          // the tools that run without asking
    #[default(180000.0)] pub window: f64, // tokens a request may take, the reply's included
    #[default(30000.0)] pub reserve: f64, // tokens for the reply (its reasoning too)
    // a prompt (the system prompt and tools with the context) past fold_above folds, down to fold_to: at
    // most what the window leaves the reply, which is fold_above's default, and fold_to's config.slack (10%) under that
    #[default(150000.0)] pub fold_above: f64,
    #[default(135000.0)] pub fold_to: f64,
    pub system: Option<String>,
    pub config: Config,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub companion: Option<String>,   // the session that is this one's companion (companion.rs)
    #[serde(default, skip_serializing_if = "Option::is_none")] pub accompanies: Option<String>, // the session this one is the companion of
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub auto: bool,               // each turn's end goes to the other
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")] pub channels: BTreeMap<String, Membership>, // the channels it's in, by name (channels.rs)
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")] pub boards: BTreeSet<String>,  // the boards it's on (boards.rs), which take a workspace, and not being a companion
    #[serde(default, skip_serializing_if = "Option::is_none")] pub claude_session: Option<String>, // on a Claude Code provider, the session Claude Code keeps, once started (claude.rs)
    #[serde(default, skip_serializing_if = "Option::is_none")] pub claude_fork: Option<ClaudeFork>, // a fork's, until its first turn: where in its parent's conversation it starts (claude.rs)
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub claude_tools: Vec<String>, // the tools Claude Code said it has as its last run started, which the page offers to allow (claude::offered)
}

/// Where a fork of a Claude Code session starts: its parent's Claude Code session, and the entry of its
/// conversation (a uuid of Claude Code's) the fork keeps up to; its first turn resumes it there as a
/// session of its own (--fork-session), which it then keeps (claude_session).
#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
pub struct ClaudeFork { pub session: String, pub at: String }

/// What a session's logs have done that some settings must then stay for: whether a chunk has closed
/// (the head is then what came before it), and whether memories have merged.
#[derive(Clone, Copy)]
pub struct Formed { pub chunked: bool, pub merged: bool }

impl Formed {
    pub fn of(s: &Session) -> Formed { Formed { chunked: s.count("layer0") > 0, merged: s.count("layer2") > 0 } }
}

/// A session's place in a channel (channels.rs): whether it hears the channel's posts (`inputs`), and
/// the most posts it may make there in any 24 hours (`per_day`; 0 or less, no limit).
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub struct Membership {
    #[serde(default)] pub inputs: bool,
    #[serde(default, skip_serializing_if = "no_limit")] pub per_day: i64,
}

/// Whether a limit of posts a day is none (0 or less), which settings leave out.
fn no_limit(per_day: &i64) -> bool { *per_day <= 0 }

impl Membership {
    /// Its limit, if it has one.
    pub fn limit(&self) -> Option<u64> { u64::try_from(self.per_day).ok().filter(|&n| n > 0) }
}

impl SessionSettings {
    /// The session this one talks with: its companion, or the one it's the companion of.
    pub fn partner(&self) -> Option<&str> { self.companion.as_deref().or(self.accompanies.as_deref()) }

    /// These settings as what `v` gives changes them: any of their fields, and any of config's. The
    /// provider must be one of `all`'s, a workspace given a directory that exists (absolute, a leading
    /// ~/ the home directory, no trailing /), fold_to at most fold_above and that at most what the window
    /// leaves the reply, chunks of more than 0 tokens, merges of 2 memories or more, and once memories have `merged`, merge_threshold as it was and merge_by_count
    /// not turned on (merging by count after merging by tokens would misread them).
    pub fn tuned(&self, v: &Value, formed: Formed, all: &Settings) -> Result<SessionSettings, String> {
        let mut new = serde_json::to_value(self).expect("settings are JSON");
        for (k, x) in v.as_object().into_iter().flatten() {
            match (k.as_str(), x) {
                ("config", Value::Object(fields)) => new["config"].as_object_mut().expect("config").extend(fields.clone()),
                _ => new[k] = x.clone(),
            }
        }
        let mut new: SessionSettings = serde_json::from_value(new).map_err(|e| format!("the settings {}: {e}", connectome::json::to_string(v)))?;
        if let Some(path) = v["workspace"].as_str().map(str::trim) {
            let dir: PathBuf = std::path::absolute(expand(path)).map_err(|e| format!("{path}: {e}"))?.components().collect();
            if !dir.is_dir() {
                return Err(format!("no directory {path}"));
            }
            new.workspace = Some(dir);
        }
        if !all.providers.contains_key(&new.provider) {
            return Err(format!("no provider {}", new.provider));
        }
        let room = new.window - new.reserve;
        if !(0.0..=room).contains(&new.fold_above) {
            return Err(format!("fold_above ({}) must be at most what the window leaves the reply ({room})", new.fold_above));
        }
        if !(0.0..=new.fold_above).contains(&new.fold_to) {
            return Err(format!("fold_to ({}) must be at most fold_above ({})", new.fold_to, new.fold_above));
        }
        if new.config.target_chunk_tokens <= 0.0 {
            return Err(format!("a chunk ({} tokens) must hold more than 0", new.config.target_chunk_tokens));
        }
        if new.config.min_merge_memories < 2 {
            return Err(format!("a merge ({} memories at least) must take 2 or more", new.config.min_merge_memories));
        }
        if formed.chunked && new.config.head_window_tokens != self.config.head_window_tokens {
            return Err("head_window_tokens stays as it is once a chunk has closed (the head is then what came before it)".into());
        }
        if formed.merged && new.config.merge_threshold != self.config.merge_threshold {
            return Err("merge_threshold stays as it is once memories have merged".into());
        }
        if formed.merged && new.config.merge_by_count && !self.config.merge_by_count {
            return Err("merge_by_count can't go on once memories have merged by tokens".into());
        }
        Ok(new)
    }
}

/// A setting that's on unless a file says otherwise.
fn on() -> bool { true }

/// A path, a leading ~/ the home directory.
pub fn expand(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

/// settings.json as it was before presets, upgraded: its `defaults`, what every new session started
/// with, become the preset named default.
pub fn upgrade(path: &Path) -> Result<(), String> {
    let mut all: Value = read(path)?;
    let defaults = all.as_object_mut().filter(|all| !all.contains_key("presets")).and_then(|all| all.remove("defaults"));
    if let Some(defaults) = defaults {
        all["presets"] = obj! {"default" => defaults};
        write(path, &all)?;
    }
    Ok(())
}

pub fn read<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// A settings file as `f` changes it, written if `f` succeeds. The hub changes every settings file
/// (once whoever made a session wrote its first).
pub fn change_global(path: &Path, f: impl FnOnce(&mut Settings) -> Result<(), String>) -> Result<Settings, String> {
    // The token endpoint rotates refresh tokens. Serialize its read/exchange/write with
    // every other writer of this settings file, including other server processes.
    let lock = std::fs::OpenOptions::new().write(true).create(true).truncate(false)
        .open(path.with_extension("lock")).map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    change(path, f)
}

pub fn change<T: Serialize + DeserializeOwned>(path: &Path, f: impl FnOnce(&mut T) -> Result<(), String>) -> Result<T, String> {
    let mut settings = read(path)?;
    f(&mut settings)?;
    write(path, &settings).map(|()| settings)
}

/// Writes a settings file (or a session's draft) whole, through a new file that then takes the old
/// one's place, so no one reads half of it.
pub fn write(path: &Path, settings: &impl Serialize) -> Result<(), String> {
    let new = path.with_extension("json.new");
    let _ = std::fs::remove_file(&new); // left by a write that stopped halfway
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let text = serde_json::to_vec_pretty(settings).expect("settings are JSON");
    let written = options.open(&new).and_then(|mut file| file.write_all(&text)).and_then(|()| std::fs::rename(&new, path));
    written.map_err(|e| format!("saving {}: {e}", path.display()))
}
