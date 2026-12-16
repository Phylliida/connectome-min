//! A read-only look at Codex's own limits, not an inference provider. The page can select a
//! registered ChatGPT connection but never an executable, Codex profile, email or workspace.
//! Codex manages its own login. Neither its credentials nor the harness's cross the stdio pipe.
use super::{Account, App, Result, decode, now};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{Mutex, mpsc},
    time::{Duration, Instant},
};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    binary: Option<PathBuf>,
    homes: BTreeMap<String, PathBuf>, // provider name -> CODEX_HOME for that provider only
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Source {
    connection: String,
    binary: PathBuf,
    home: Option<PathBuf>,
}

impl Source {
    fn for_provider(app: &App, provider: &str, connection: String, manual: bool) -> Result<Option<Self>> {
        let config = match fs::read(app.root.join("codex.json")) {
            Ok(bytes) => Some(serde_json::from_slice::<Config>(&bytes).map_err(|_| "Check the server's codex.json.")?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return Err("Can't read the server's codex.json.".into()),
        };
        let exe = env::var_os("CONNECTOME_CODEX_BIN").map(PathBuf::from);
        if !manual && exe.is_none() && config.is_none() { return Ok(None) }
        let mut config = config.unwrap_or_default();
        let binary = exe.or(config.binary).or_else(|| {
            env::split_paths(&env::var_os("PATH")?).filter(|p| p.is_absolute())
                .map(|dir| dir.join(format!("codex{}", env::consts::EXE_SUFFIX))).find(|p| p.is_file())
        }).filter(|p| p.is_absolute() && p.is_file())
            .ok_or("Codex not found. Set CONNECTOME_CODEX_BIN to its absolute path on the server.")?;
        let home = config.homes.remove(provider).or_else(|| env::var_os("CODEX_HOME").map(PathBuf::from));
        if home.as_ref().is_some_and(|dir| !dir.is_absolute() || !dir.is_dir()) {
            return Err("Check the Codex home for this provider on the server.".into());
        }
        Ok(Some(Self { connection, binary, home }))
    }
}

// The ID token was verified at registration. Some registrations don't supply workspace metadata.
// Compare it locally when present. This is never an access token or a reason to refresh either login.
struct Expected {
    email: String,
    workspace: Option<String>,
}

impl Expected {
    fn from(account: &Account) -> Result<Self> {
        let grant = account.grant.as_ref().filter(|g| g.enabled()).ok_or("Connect this ChatGPT account first.")?;
        if !account.email.contains('@') { return Err("No email to match to a Codex login.".into()) }
        let claims: Option<Value> = grant.id_token.split('.').nth(1).and_then(|s| decode(s).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        let workspace = claims.as_ref().and_then(|v| v["https://api.openai.com/auth"]["chatgpt_account_id"].as_str())
            .filter(|s| !s.is_empty()).map(str::to_owned);
        Ok(Self { email: account.email.clone(), workspace })
    }

    fn check(&self, login: &Value) -> Result<()> {
        let account = &login["account"];
        if account["type"] != "chatgpt" || !account["email"].as_str().is_some_and(|e| e.eq_ignore_ascii_case(&self.email)) {
            return Err("Sign in to Codex on the server with this ChatGPT account.".into());
        }
        if let (Some(expected), Some(actual)) = (self.workspace.as_deref(), workspace(login)) && expected != actual {
            return Err(WRONG_WORKSPACE.into());
        }
        Ok(())
    }
}

const WRONG_WORKSPACE: &str = "Codex is using a different workspace.";
const DISCONNECTED: &str = "Codex disconnected during the limits check.";
fn workspace(login: &Value) -> Option<&str> { login["workspaceRouting"]["chatgptAccountId"].as_str() }

/// Project only the usage windows into the page's reply. A gateway's dollar spend and model-specific
/// buckets aren't percentages of the default Codex allowance.
fn snapshot(result: &Value, matched: bool) -> Result<Value> {
    let bucket = result["rateLimitsByLimitId"].get("codex").unwrap_or(&result["rateLimits"]);
    if bucket["individualLimit"].is_object() || bucket["limitId"].as_str().is_some_and(|k| k != "codex") {
        return Err("No default Codex limits reported.".into());
    }
    let windows: Vec<_> = ["primary", "secondary"].iter().filter_map(|key| {
        let w = &bucket[*key];
        let used = w["usedPercent"].as_u64().filter(|n| *n <= 100)?;
        let minutes = w["windowDurationMins"].as_u64().filter(|n| *n > 0);
        let reset = w["resetsAt"].as_u64().filter(|n| *n > 0 && *n <= 253402300799);
        Some(json!({"slot":key, "used":used, "minutes":minutes, "reset":reset}))
    }).collect();
    if windows.is_empty() { return Err("Codex reported no usage windows for this account.".into()) }
    Ok(json!({"at":now(), "matched":matched, "windows":windows}))
}

fn exchange(reader: impl Read, mut writer: impl Write, expected: Expected) -> Result<Value> {
    let mut lines = BufReader::new(reader.take(2 << 20)).lines();
    let mut call = |id, method: &str, params: Value| -> Result<Value> {
        let request = json!({"id":id,"method":method,"params":params});
        writeln!(writer, "{request}").and_then(|_| writer.flush()).map_err(|_| DISCONNECTED)?;
        for line in lines.by_ref() {
            let m: Value = serde_json::from_str(&line.map_err(|_| DISCONNECTED)?).map_err(|_| DISCONNECTED)?;
            if m["id"] != id || m.get("method").is_some() { continue }
            if m.get("error").is_some() { return Err("Codex couldn't read limits. Check its sign-in on the server.".into()) }
            if method == "initialize" {
                writeln!(writer, "{}", json!({"method":"initialized"})).map_err(|_| DISCONNECTED)?;
            }
            return Ok(m["result"].clone());
        }
        Err(DISCONNECTED.into())
    };
    call(1, "initialize", json!({"clientInfo":{"name":"connectome_usage","title":"Connectome usage","version":"1.0"}}))?;
    let login = call(2, "account/read", json!({"refreshToken":false}))?;
    expected.check(&login)?;
    let result = call(3, "account/rateLimits/read", json!({"excludeResetCreditDetails":true}))?;
    // A profile can change during a check. Don't attribute its reply to the previous login.
    let after = call(4, "account/read", json!({"refreshToken":false}))?;
    expected.check(&after)?;
    if login["userId"] != after["userId"] || workspace(&login) != workspace(&after) {
        return Err("Codex changed accounts. Check again.".into());
    }
    let mut id = expected.workspace.as_deref();
    for actual in [workspace(&login), result["accountId"].as_str()].into_iter().flatten() {
        if id.is_some_and(|old| old != actual) { return Err(WRONG_WORKSPACE.into()) }
        id = Some(actual);
    }
    if expected.workspace.is_some() && workspace(&login).is_none() && !result["accountId"].is_string() {
        return Err("Codex did not identify the workspace for this account.".into());
    }
    snapshot(&result, expected.workspace.is_some())
}

fn read(source: &Source, expected: Expected) -> Result<Value> {
    let mut cmd = Command::new(&source.binary);
    cmd.args(["app-server", "--listen", "stdio://"]).env_clear()
        .current_dir(env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/")))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    for key in ["HOME", "PATH", "USER", "USERPROFILE", "SYSTEMROOT", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
                "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"] {
        if let Some(value) = env::var_os(key) { cmd.env(key, value); }
    }
    if let Some(dir) = &source.home { cmd.env("CODEX_HOME", dir); }
    let mut child = cmd.spawn().map_err(|_| "Could not start Codex on the server.")?;
    let (input, output) = (child.stdout.take().expect("piped"), child.stdin.take().expect("piped"));
    let (send, recv) = mpsc::sync_channel(1);
    std::thread::spawn(move || drop(send.send(exchange(input, output, expected))));
    let result = recv.recv_timeout(Duration::from_secs(15));
    let _ = child.kill();
    let _ = child.wait();
    result.map_err(|_| "Codex limits check timed out.".to_string())?
}

/// Only a server-configured installation polls automatically; otherwise the check is manual.
/// Serialize requests across pages, reusing recent answers (including failures) for the same login.
pub(super) fn limits(app: &App, body: &Value) -> Result<Value> {
    let name = body["provider"].as_str().ok_or("Missing ChatGPT provider")?;
    let settings = app.settings()?;
    let account = settings.providers.get(name).and_then(|p| p.chatgpt.as_ref()).ok_or("Unknown ChatGPT provider")?;
    let id = account.limits_id();
    if body["connection"] != id { return Err("ChatGPT connection changed. Reload this page.".into()) }
    let manual = body["manual"] == true;
    let Some(source) = Source::for_provider(app, name, id, manual)? else { return Ok(json!({"manual":true})) };
    let expected = Expected::from(account)?;
    static CACHE: Mutex<BTreeMap<Source, (Instant, Result<Value>)>> = Mutex::new(BTreeMap::new());
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|_, (at, _)| at.elapsed() < Duration::from_secs(50));
    if let Some((at, cached)) = cache.get(&source) && (!manual || at.elapsed() < Duration::from_secs(5)) {
        return cached.clone();
    }
    let answer = read(&source, expected);
    cache.insert(source, (Instant::now(), answer.clone()));
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    fn login(email: &str) -> Value {
        json!({"account":{"type":"chatgpt","email":email,"workspaceName":"Home"}})
    }
    fn expected(workspace: Option<&str>) -> Expected {
        Expected { email: "u@example.test".into(), workspace: workspace.map(str::to_string) }
    }
    fn replies(start: Value, end: Value) -> String {
        [json!({"id":1,"result":{}}), json!({"method":"account/updated","params":{}}),
            json!({"id":2,"result":start}),
            json!({"id":3,"result":{"accountId":"w","rateLimits":{"primary":null,
                "secondary":{"usedPercent":72,"windowDurationMins":10080,"resetsAt":1900000000}},"private":"never sent"}}),
            json!({"id":4,"result":end})].map(|v| v.to_string()).join("\n")
    }

    #[test]
    fn only_ask_for_limits_of_the_matching_login() {
        let user = login("U@example.test");
        let other = login("another@example.test");
        let mut out = vec![];
        assert!(exchange(replies(other.clone(), user.clone()).as_bytes(), &mut out, expected(None)).is_err());
        assert!(!String::from_utf8(out).unwrap().contains("rateLimits"));
        assert!(exchange(replies(user.clone(), other).as_bytes(), std::io::sink(), expected(None)).is_err());
        let lines = replies(user.clone(), user);
        assert!(exchange(lines.as_bytes(), std::io::sink(), expected(Some("different"))).is_err());
        let mut sent = vec![];
        let result = exchange(lines.as_bytes(), &mut sent, expected(Some("w"))).unwrap();
        assert_eq!(result["windows"], json!([{"slot":"secondary","used":72,"minutes":10080,"reset":1900000000}]));
        assert_eq!(result["matched"], true);
        assert!(!result.to_string().contains("never sent"));
        let requests: Vec<Value> = String::from_utf8(sent).unwrap().lines().map(|s| serde_json::from_str(s).unwrap()).collect();
        let methods: Vec<_> = requests.iter().map(|v| v["method"].as_str().unwrap()).collect();
        assert_eq!(methods, ["initialize", "initialized", "account/read", "account/rateLimits/read", "account/read"]);
        assert_eq!(requests[2]["params"]["refreshToken"], false);
        assert_eq!(requests[3]["params"]["excludeResetCreditDetails"], true);
        assert_eq!(exchange(lines.as_bytes(), std::io::sink(), expected(None)).unwrap()["matched"], false);
        assert!(exchange(&b""[..], std::io::sink(), expected(None)).is_err());
    }

    #[test]
    fn only_codex_windows_with_real_percentages() {
        let other = json!({"limitId":"model-1","primary":{"usedPercent":42}});
        assert!(snapshot(&json!({"rateLimits":other}), false).is_err());
        let r = json!({"rateLimits":other,"rateLimitsByLimitId":{"codex":{"primary":{"usedPercent":0},
            "secondary":{"usedPercent":101}}}});
        let result = snapshot(&r, true).unwrap();
        assert_eq!(result["windows"], json!([{"slot":"primary","used":0,"minutes":null,"reset":null}]));
        assert!(snapshot(&json!({"rateLimits":{"primary":{"usedPercent":-1}}}), false).is_err());
        assert!(snapshot(&json!({"rateLimits":{"individualLimit":{"remainingPercent":73}}}), false).is_err());
    }
}
