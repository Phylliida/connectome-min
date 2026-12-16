//! Sign in with ChatGPT for locally hosted apps. The web page only sees a loopback
//! launch link, a status ticket, and the public account/model list.
use crate::{
    App,
    settings::{self, Provider, Settings},
};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD as B64};
use percent_encoding::{NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};
use ring::{
    digest,
    rand::{SecureRandom, SystemRandom},
    signature,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{Mutex, mpsc},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

mod limits;

const ISSUER: &str = "https://auth.openai.com";
const TOKEN: &str = "https://auth.openai.com/api/accounts/oauth/token";
pub const API: &str = "https://api.openai.com/v1";
const DISCOVERY: &str = "https://auth.openai.com/.well-known/openid-configuration";
const DYNAMIC: &str = "dynamic_agent_client";
const DIRECT: &str = "chatgpt.tokens.use.direct";
const SCOPES: &str = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const TIMEOUT: Duration = Duration::from_secs(30);
const LOGIN_TIME: Duration = Duration::from_secs(300);
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Serialize, Deserialize)]
pub struct Account {
    client_id: String,
    subject: String,
    email: String,
    grant: Option<Grant>,
    labels: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    efforts: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Grant {
    access_token: String,
    refresh_token: String,
    id_token: String,
    expires_at: u64,
    scope: String,
}

impl Account {
    /// A routing ID stable across restarts, distinct for each registration and fork.
    /// Keep names, account identifiers and credentials out of the header.
    pub fn session_id(&self, name: &str) -> String {
        let key = json!(["connectome", self.client_id, self.subject, name]).to_string();
        B64.encode(digest::digest(&digest::SHA256, key.as_bytes()))
    }

    // Identify a registration across sessions without putting an email, subject, or token in the log.
    pub fn usage_id(&self) -> String {
        let identity = json!(["usage", self.client_id, self.subject]).to_string();
        B64.encode(digest::digest(&digest::SHA256, identity.as_bytes()))
    }

    // Reconnecting (even to a different workspace under the same provider name) must drop old limits.
    fn limits_id(&self) -> String {
        let id = json!([self.usage_id(), self.email, self.grant.as_ref().map(|g| &g.id_token)]).to_string();
        B64.encode(digest::digest(&digest::SHA256, id.as_bytes()))
    }

    pub fn shown(&self) -> Value {
        json!({"limits_id": self.limits_id(), "email": self.email, "signed_in": self.grant.is_some(), "connected": self.grant.as_ref().is_some_and(Grant::enabled), "labels": self.labels, "efforts": self.efforts})
    }
}

impl Grant {
    fn enabled(&self) -> bool {
        self.scope.split_whitespace().any(|s| s == DIRECT)
    }
    fn exchange(v: &Value, old: Option<&Grant>) -> Result<Self> {
        let retain = |key: &str, saved: Option<&String>| {
            v[key]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| saved.cloned())
                .ok_or_else(|| format!("OpenAI returned no {key}"))
        };
        if !required(v, "token_type")?.eq_ignore_ascii_case("bearer") {
            return Err("Expected a bearer token".into());
        }
        Ok(Self {
            access_token: required(v, "access_token")?.into(),
            refresh_token: match retain("refresh_token", old.map(|g| &g.refresh_token)) {
                Err(_)
                    if !v["scope"].as_str().unwrap_or("").split_whitespace().any(|s| s == DIRECT)
                        && old.is_none() =>
                {
                    String::new()
                }
                token => token?,
            },
            id_token: retain("id_token", old.map(|g| &g.id_token))?,
            expires_at: now().saturating_add(v["expires_in"].as_u64().ok_or("Missing token lifetime")?),
            scope: retain("scope", old.map(|g| &g.scope))?,
        })
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}
fn required<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key].as_str().filter(|s| !s.is_empty()).ok_or_else(|| format!("Missing {key} in OpenAI response"))
}
fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    SystemRandom::new().fill(&mut bytes).map_err(|_| "System randomness unavailable")?;
    Ok(bytes)
}
fn host_id() -> Result<String> {
    let mut b = random::<16>()?;
    b[6] = (b[6] & 15) | 64;
    b[8] = (b[8] & 63) | 128;
    let h: String = b.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("urn:uuid:{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..]))
}

struct HttpError {
    message: String,
    oauth: Option<String>,
}
impl From<String> for HttpError {
    fn from(message: String) -> Self {
        Self { message, oauth: None }
    }
}
fn json_response(
    r: std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>,
) -> std::result::Result<Value, HttpError> {
    let mut r = r.map_err(|e| e.to_string())?;
    let status = r.status();
    let bytes = r.body_mut().with_config().limit(4 << 20).read_to_vec().map_err(|e| e.to_string())?;
    let value = serde_json::from_slice::<Value>(&bytes);
    if !status.is_success() {
        let code =
            value.as_ref().ok().and_then(|v| v["error"].as_str().or_else(|| v["error"]["code"].as_str()));
        return Err(HttpError {
            message: format!("OpenAI HTTP {status}: {}", code.unwrap_or("request failed")),
            oauth: code.map(str::to_owned),
        });
    }
    value.map_err(|_| "Invalid JSON from OpenAI".to_owned().into())
}
fn http_json(r: std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<Value> {
    json_response(r).map_err(|e| e.message)
}
fn get_json(agent: &ureq::Agent, url: &str) -> Result<Value> {
    http_json(agent.get(url).config().max_redirects(0).timeout_global(Some(TIMEOUT)).build().call())
}
fn exchange(agent: &ureq::Agent, fields: &[(&str, &str)]) -> std::result::Result<Value, HttpError> {
    json_response(
        agent
            .post(TOKEN)
            .config()
            .max_redirects(0)
            .timeout_global(Some(TIMEOUT))
            .build()
            .send_form(fields.iter().copied()),
    )
}
fn discovery(agent: &ureq::Agent) -> Result<Value> {
    let v = get_json(agent, DISCOVERY)?;
    if v["issuer"] != ISSUER {
        return Err("Unexpected OpenID issuer".into());
    }
    Ok(v)
}
fn https_endpoint<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    required(v, key)?.strip_prefix("https://").ok_or("Expected an HTTPS OpenID endpoint")?;
    required(v, key)
}

fn decode(s: &str) -> Result<Vec<u8>> {
    B64.decode(s).map_err(|_| "Invalid OpenID token encoding".into())
}
fn claims(jwt: &str, keys: &Value, client: &str, nonce: Option<&str>, time: u64) -> Result<Value> {
    let parts: Vec<_> = jwt.split('.').collect();
    let [header, payload, sig] = parts.as_slice() else { return Err("Malformed ID token".into()) };
    let h: Value = serde_json::from_slice(&decode(header)?).map_err(|_| "Invalid ID token header")?;
    if h["alg"] != "RS256" {
        return Err("Unsupported ID token algorithm".into());
    }
    let kid = required(&h, "kid")?;
    let key = keys["keys"]
        .as_array()
        .and_then(|ks| {
            ks.iter().find(|k| {
                k["kid"] == kid
                    && k["kty"] == "RSA"
                    && (k["use"].is_null() || k["use"] == "sig")
                    && (k["alg"].is_null() || k["alg"] == "RS256")
            })
        })
        .ok_or("Unknown OpenID signing key")?;
    let rsa = signature::RsaPublicKeyComponents {
        n: decode(required(key, "n")?)?,
        e: decode(required(key, "e")?)?,
    };
    rsa.verify(
        &signature::RSA_PKCS1_2048_8192_SHA256,
        format!("{header}.{payload}").as_bytes(),
        &decode(sig)?,
    )
    .map_err(|_| "Invalid ID token signature")?;
    let c: Value = serde_json::from_slice(&decode(payload)?).map_err(|_| "Invalid ID token claims")?;
    let multiple = c["aud"].as_array();
    let audience = c["aud"] == client || multiple.is_some_and(|a| a.iter().any(|x| x == client));
    if c["iss"] != ISSUER
        || !audience
        || ((multiple.is_some_and(|a| a.len() > 1) || !c["azp"].is_null()) && c["azp"] != client)
        || c["exp"].as_u64().unwrap_or(0) <= time
        || c["nbf"].as_u64().is_some_and(|t| t > time)
        || nonce.is_some_and(|n| c["nonce"] != n)
    {
        return Err("ID token did not match this sign-in or has expired".into());
    }
    required(&c, "sub")?;
    Ok(c)
}
fn verify(agent: &ureq::Agent, jwt: &str, client: &str, nonce: Option<&str>) -> Result<Value> {
    let meta = discovery(agent)?;
    let keys = get_json(agent, https_endpoint(&meta, "jwks_uri")?)?;
    claims(jwt, &keys, client, nonce, now())
}

pub struct Plan {
    path: PathBuf,
    provider: String,
    pub usage_id: std::sync::OnceLock<String>,
}
impl Plan {
    pub fn new(app: &App, provider: &str) -> Self {
        Self { path: app.settings_path(), provider: provider.into(), usage_id: Default::default() }
    }
    pub fn provider(&self) -> &str {
        &self.provider
    }
    fn account<'a>(&self, all: &'a Settings) -> Result<&'a Account> {
        all.providers
            .get(&self.provider)
            .and_then(|p| p.chatgpt.as_ref())
            .ok_or_else(|| "ChatGPT account unavailable".into())
    }
    // A concurrent request may already have rotated the token that received a 401.
    pub fn access(&self, agent: &ureq::Agent, rejected: Option<&str>) -> Result<String> {
        let usable = |a: &Account| -> Result<Option<String>> {
            self.usage_id.get_or_init(|| a.usage_id());
            let g = a
                .grant
                .as_ref()
                .filter(|g| g.enabled())
                .ok_or("Enable ChatGPT plan usage in Settings → Providers")?;
            Ok((g.expires_at > now() + 60 && rejected != Some(&g.access_token))
                .then(|| g.access_token.clone()))
        };
        if let Some(t) = usable(self.account(&settings::read(&self.path)?)?)? {
            return Ok(t);
        }
        let all = settings::change_global(&self.path, |all| {
            let a = self.account(all)?;
            if usable(a)?.is_some() {
                return Ok(());
            }
            let old = a.grant.as_ref().ok_or("Sign in with ChatGPT")?;
            let v = match exchange(
                agent,
                &[
                    ("grant_type", "refresh_token"),
                    ("refresh_token", &old.refresh_token),
                    ("client_id", &a.client_id),
                    ("resource", API),
                ],
            ) {
                Ok(v) => v,
                Err(e)
                    if matches!(
                        e.oauth.as_deref(),
                        Some(
                            "invalid_grant"
                                | "invalid_refresh_token"
                                | "token_expired"
                                | "refresh_token_expired"
                                | "refresh_token_invalidated"
                                | "refresh_token_reused"
                        )
                    ) =>
                {
                    let p = all.providers.get_mut(&self.provider).unwrap();
                    p.chatgpt.as_mut().unwrap().grant = None;
                    p.models.clear();
                    return Ok(());
                }
                Err(e) => return Err(e.message),
            };
            // A refresh renews the same registered grant. Keep the previously verified
            // ID token as the reauthorization hint (an expired hint is supported).
            let mut g = Grant::exchange(&v, Some(old))?;
            g.id_token.clone_from(&old.id_token);
            all.providers.get_mut(&self.provider).unwrap().chatgpt.as_mut().unwrap().grant = Some(g);
            Ok(())
        })?;
        let grant = self
            .account(&all)?
            .grant
            .as_ref()
            .filter(|g| g.enabled())
            .ok_or("Reconnect this ChatGPT account in Settings → Providers")?;
        Ok(grant.access_token.clone())
    }
}

#[derive(Clone, Default)]
struct ModelCatalog {
    slugs: Vec<String>,
    labels: BTreeMap<String, String>,
    efforts: BTreeMap<String, Vec<String>>,
}

fn models(agent: &ureq::Agent, token: &str) -> Result<ModelCatalog> {
    let v = http_json(
        agent
            .get(format!("{API}/models"))
            .header("Authorization", format!("Bearer {token}"))
            .config()
            .max_redirects(0)
            .timeout_global(Some(TIMEOUT))
            .build()
            .call(),
    )?;
    let mut catalog = ModelCatalog::default();
    let models = v["models"].as_array().ok_or("Missing ChatGPT model catalog")?;
    for m in models.iter().filter(|m| m["visibility"] == "list") {
        let slug = required(m, "slug")?;
        catalog.slugs.push(slug.into());
        catalog.labels.insert(slug.into(), m["display_name"].as_str().unwrap_or(slug).into());
        if let Some(levels) = m["supported_reasoning_levels"].as_array() {
            let efforts = levels.iter().filter_map(|l| l["effort"].as_str()).map(str::to_owned).collect();
            catalog.efforts.insert(slug.into(), efforts);
        }
    }
    Ok(catalog)
}

struct Attempt {
    state: String,
    nonce: String,
    verifier: String,
    redirect: String,
    host: String,
    existing: Option<Account>,
}
impl Attempt {
    fn authorize(&self) -> String {
        let challenge = B64.encode(digest::digest(&digest::SHA256, self.verifier.as_bytes()));
        let client = self.existing.as_ref().map_or(DYNAMIC, |a| a.client_id.as_str());
        let mut fields = vec![
            ("client_id", client),
            ("ext_agent_host_id", &self.host),
            ("response_type", "code"),
            ("redirect_uri", &self.redirect),
            ("scope", SCOPES),
            ("resource", API),
            ("state", &self.state),
            ("nonce", &self.nonce),
            ("code_challenge_method", "S256"),
            ("code_challenge", &challenge),
        ];
        match &self.existing {
            None => fields.push(("agent_name_hint", "Connectome")),
            Some(a) => {
                if let Some(g) = &a.grant {
                    fields.push(("id_token_hint", &g.id_token));
                }
                if !a.grant.as_ref().is_some_and(Grant::enabled) {
                    fields.push(("prompt", "consent"));
                }
            }
        }
        let params = fields
            .into_iter()
            .map(|(k, v)| format!("{k}={}", utf8_percent_encode(v, NON_ALPHANUMERIC)))
            .collect::<Vec<_>>()
            .join("&");
        format!("{ISSUER}/api/accounts/authorize?{params}")
    }
    fn finish(&self, agent: &ureq::Agent, query: &BTreeMap<String, String>, path: &Path) -> Result<String> {
        if query.get("state") != Some(&self.state) {
            return Err("Callback state mismatch".into());
        }
        if query.contains_key("error") {
            return Err("ChatGPT sign-in was declined or canceled".into());
        }
        let returned = query.get("client_id");
        let client = match &self.existing {
            Some(a) if returned.is_none_or(|id| id == &a.client_id) => &a.client_id,
            Some(_) => return Err("Callback registration changed".into()),
            None => returned
                .filter(|c| !c.is_empty() && c.as_str() != DYNAMIC)
                .ok_or("Registration did not return a client ID")?,
        };
        let code = query.get("code").ok_or("Missing authorization code")?;
        let v = exchange(
            agent,
            &[
                ("grant_type", "authorization_code"),
                ("code", code),
                ("client_id", client),
                ("code_verifier", &self.verifier),
                ("redirect_uri", &self.redirect),
                ("resource", API),
            ],
        )
        .map_err(|e| e.message)?;
        let c = verify(agent, required(&v, "id_token")?, client, Some(&self.nonce))?;
        let sub = required(&c, "sub")?;
        if self.existing.as_ref().is_some_and(|a| a.subject != sub) {
            return Err("ChatGPT account changed during sign-in".into());
        }
        let grant = Grant::exchange(&v, None)?;
        let catalog = if grant.enabled() {
            models(agent, &grant.access_token)
        } else {
            Err("Sign-in succeeded. Enable ChatGPT plan usage to run a model.".into())
        };
        let choices = catalog.as_ref().cloned().unwrap_or_default();
        let email = c["email"].as_str().unwrap_or("ChatGPT account").to_owned();
        let account = Account {
            client_id: client.clone(),
            subject: sub.into(),
            email: email.clone(),
            grant: Some(grant),
            labels: choices.labels,
            efforts: choices.efforts,
        };
        settings::change_global(path, |s| {
            let existing =
                s.providers.iter().find(|(_, p)| p.chatgpt.as_ref().is_some_and(|a| a.client_id == *client));
            if existing.is_some_and(|(_, p)| p.chatgpt.as_ref().unwrap().subject != sub) {
                return Err("ChatGPT registration identity changed".into());
            }
            let name = if let Some((name, _)) = existing {
                name.clone()
            } else {
                let label = format!("ChatGPT ({email})");
                (1..)
                    .map(|i| if i == 1 { label.clone() } else { format!("{label} {i}") })
                    .find(|n| !s.providers.contains_key(n))
                    .unwrap()
            };
            s.providers.insert(
                name,
                Provider {
                    chatgpt: Some(account),
                    models: choices.slugs,
                    ..Provider::default()
                },
            );
            Ok(())
        })?;
        catalog.map(|_| {
            format!("Connected as {email}. Choose this provider and a model in your session or preset.")
        })
    }
}

type Pending = (Instant, mpsc::Receiver<Result<String>>);
#[derive(Default)]
pub struct Logins(Mutex<BTreeMap<String, Pending>>);

fn params(query: &str) -> Result<BTreeMap<String, String>> {
    let decode = |s: &str| {
        percent_decode_str(&s.replace('+', " "))
            .decode_utf8()
            .map(|s| s.into_owned())
            .map_err(|_| "Malformed OAuth callback")
    };
    let mut values = BTreeMap::new();
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').ok_or("Malformed OAuth callback")?;
        if values.insert(decode(k)?, decode(v)?).is_some() {
            return Err("Repeated OAuth callback parameter".into());
        }
    }
    Ok(values)
}
fn respond(s: &mut TcpStream, status: &str, headers: &str, body: &str) {
    let _ = write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'none'\r\nConnection: close\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
}
fn target(s: &TcpStream, addr: &str) -> Option<String> {
    let mut r = BufReader::new(s.take(24 * 1024));
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let target = line.strip_prefix("GET ")?.split_once(' ')?.0.to_owned();
    let mut valid_host = false;
    loop {
        line.clear();
        if r.read_line(&mut line).ok()? == 0 {
            return None;
        }
        if line == "\r\n" {
            return valid_host.then_some(target);
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("host")
        {
            valid_host = v.trim() == addr;
        }
    }
}
fn callback(
    listener: TcpListener,
    ticket: &str,
    a: Attempt,
    agent: &ureq::Agent,
    path: &Path,
) -> Result<String> {
    let addr = listener.local_addr().map_err(|e| e.to_string())?.to_string();
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + LOGIN_TIME;
    while Instant::now() < deadline {
        let mut stream = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(80));
                continue;
            }
            Err(e) => return Err(e.to_string()),
        };
        stream.set_read_timeout(Some(Duration::from_secs(2))).map_err(|e| e.to_string())?;
        let request = target(&stream, &addr).unwrap_or_default();
        if request == format!("/start/{ticket}") {
            respond(
                &mut stream,
                "302 Found",
                &format!("Location: {}\r\n", a.authorize()),
                "Opening ChatGPT.",
            );
            continue;
        }
        if let Some(query) = request.strip_prefix("/auth/callback?").and_then(|q| params(q).ok())
            && query.get("state") == Some(&a.state)
        {
            let result = a.finish(agent, &query, path);
            let msg = if result.is_ok() {
                "Connected. Return to Connectome."
            } else {
                "Return to Connectome for the sign-in result."
            };
            respond(&mut stream, "200 OK", "", msg);
            return result;
        }
        respond(&mut stream, "400 Bad Request", "", "Invalid sign-in request.");
    }
    Err("Sign-in expired. Choose Continue with ChatGPT to try again.".into())
}

fn begin(app: &App, body: &Value) -> Result<Value> {
    let path = app.settings_path();
    let mut pending = app.logins.0.lock().map_err(|_| "Sign-in unavailable")?;
    pending.retain(|_, (until, _)| *until > Instant::now());
    if pending.len() >= 8 {
        return Err("Finish an open ChatGPT sign-in first".into());
    }
    let all = settings::change_global(&path, |s| {
        if s.chatgpt_host.is_none() {
            s.chatgpt_host = Some(host_id()?);
        }
        Ok(())
    })?;
    let existing = body["provider"]
        .as_str()
        .map(|name| all.providers.get(name).and_then(|p| p.chatgpt.clone()).ok_or("Unknown ChatGPT account"))
        .transpose()?;
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("ChatGPT callback listener: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let ticket = B64.encode(random::<32>()?);
    let attempt = Attempt {
        state: B64.encode(random::<32>()?),
        nonce: B64.encode(random::<32>()?),
        verifier: B64.encode(random::<32>()?),
        redirect: format!("http://{addr}/auth/callback"),
        host: all.chatgpt_host.ok_or("Missing host ID")?,
        existing,
    };
    let (tx, rx) = mpsc::channel();
    pending.insert(ticket.clone(), (Instant::now() + LOGIN_TIME + Duration::from_secs(180), rx));
    let link = format!("http://{addr}/start/{ticket}");
    let (thread_ticket, agent) = (ticket.clone(), app.agent.clone());
    std::thread::spawn(move || {
        let _ = tx.send(callback(listener, &thread_ticket, attempt, &agent, &path));
    });
    Ok(json!({"url":link,"ticket":ticket}))
}
fn poll(app: &App, ticket: &str) -> Result<Value> {
    let mut pending = app.logins.0.lock().map_err(|_| "Sign-in unavailable")?;
    let (_, rx) = pending.get(ticket).ok_or("Unknown or expired sign-in")?;
    let result = match rx.try_recv() {
        Ok(r) => r,
        Err(mpsc::TryRecvError::Empty) => return Ok(json!({"pending":true})),
        Err(_) => Err("Sign-in ended unexpectedly".into()),
    };
    pending.remove(ticket);
    result.map(|msg| json!({"message":msg}))
}

fn disconnect(app: &App, name: &str) -> Result<String> {
    let mut message = "Signed out.".to_string();
    settings::change_global(&app.settings_path(), |all| {
        let p = all.providers.get_mut(name).ok_or("Unknown provider")?;
        let a = p.chatgpt.as_mut().ok_or("Unknown ChatGPT account")?;
        if let Some(g) = a.grant.take().filter(|g| !g.refresh_token.is_empty()) {
            let revoke = || -> Result<()> {
                let meta = discovery(&app.agent)?;
                let resp = app
                    .agent
                    .post(https_endpoint(&meta, "revocation_endpoint")?)
                    .config()
                    .max_redirects(0)
                    .timeout_global(Some(TIMEOUT))
                    .build()
                    .send_form([
                        ("token", &*g.refresh_token),
                        ("token_type_hint", "refresh_token"),
                        ("client_id", &a.client_id),
                    ])
                    .map_err(|e| e.to_string())?;
                if resp.status().is_success() { Ok(()) } else { Err(resp.status().to_string()) }
            };
            if revoke().is_err() {
                std::thread::sleep(Duration::from_millis(500));
                if revoke().is_err() {
                    message = "Signed out locally. OpenAI did not confirm revocation. You can disconnect Connectome in ChatGPT settings.".into();
                }
            }
        }
        p.models.clear();
        a.labels.clear();
        a.efforts.clear();
        Ok(())
    })?;
    Ok(message)
}

pub fn route(app: &App, action: &str, body: &Value) -> Result<Value> {
    match action {
        "limits" => limits::limits(app, body),
        "start" => begin(app, body),
        "status" => poll(app, body["ticket"].as_str().ok_or("Missing sign-in ticket")?),
        "disconnect" => disconnect(app, body["provider"].as_str().ok_or("Missing ChatGPT provider")?)
            .map(|message| json!({ "message":message })),
        "models" => {
            let name = body["provider"].as_str().ok_or("Missing ChatGPT provider")?;
            let plan = Plan::new(app, name);
            let token = plan.access(&app.agent, None)?;
            let list = models(&app.agent, &token)?;
            settings::change_global(&app.settings_path(), |s| {
                let p = s.providers.get_mut(name).ok_or("ChatGPT account unavailable")?;
                let a = p.chatgpt.as_mut().ok_or("ChatGPT account unavailable")?;
                if !a.grant.as_ref().is_some_and(Grant::enabled) {
                    return Err("ChatGPT is signed out".into());
                }
                p.models = list.slugs;
                a.labels = list.labels;
                a.efforts = list.efforts;
                Ok(())
            })?;
            Ok(json!({"message":"Updated available models."}))
        }
        _ => Err("Unknown ChatGPT action".into()),
    }
}

#[cfg(test)]
mod tests;
