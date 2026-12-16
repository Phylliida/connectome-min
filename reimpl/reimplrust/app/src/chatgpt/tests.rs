//! Exercise the production OAuth, refresh and Responses clients over in-memory HTTP.
use super::*;
use crate::hub::{Event, Job, Msg};
use std::{collections::VecDeque, io::Cursor, sync::Arc};
use ureq::{
    Agent, Error,
    config::Config,
    http::Uri,
    unversioned::{
        resolver::{ResolvedSocketAddrs, Resolver},
        transport::{Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, Transport},
    },
};

#[derive(Debug)]
struct Local;
impl Resolver for Local {
    fn resolve(
        &self,
        _: &Uri,
        _: &Config,
        _: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, Error> {
        let mut addrs = self.empty();
        addrs.push("127.0.0.1:443".parse().unwrap());
        Ok(addrs)
    }
}
type Records = Arc<Mutex<Vec<Vec<u8>>>>;
#[derive(Debug, Clone, Default)]
struct Mock {
    responses: Arc<Mutex<VecDeque<(String, String)>>>,
    requests: Records,
}
impl Mock {
    fn reply(&self, url: &str, status: u16, body: &str) {
        self.reply_with_headers(url, status, "", body);
    }
    fn reply_with_headers(&self, url: &str, status: u16, headers: &str, body: &str) {
        let raw = format!(
            "HTTP/1.1 {status} Mock\r\n{headers}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        self.responses.lock().unwrap().push_back((url.to_owned(), raw));
    }
    fn json(&self, url: &str, body: Value) {
        self.reply(url, 200, &body.to_string());
    }
    fn agent(&self) -> Agent {
        Agent::with_parts(
            Agent::config_builder().proxy(None).http_status_as_error(false).build(),
            self.clone(),
            Local,
        )
    }
}
impl<T: Transport> Connector<T> for Mock {
    type Out = Wire;
    fn connect(&self, d: &ConnectionDetails, _: Option<T>) -> std::result::Result<Option<Wire>, Error> {
        let (url, response) = self.responses.lock().unwrap().pop_front().expect("unexpected request");
        assert_eq!(url, d.uri.to_string());
        let mut records = self.requests.lock().unwrap();
        let index = records.len();
        records.push(vec![]);
        Ok(Some(Wire {
            buf: LazyBuffers::new(8192, 8192),
            response: Cursor::new(response.into_bytes()),
            records: self.requests.clone(),
            index,
        }))
    }
}
#[derive(Debug)]
struct Wire {
    buf: LazyBuffers,
    response: Cursor<Vec<u8>>,
    records: Records,
    index: usize,
}
impl Transport for Wire {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buf
    }
    fn transmit_output(&mut self, n: usize, _: NextTimeout) -> std::result::Result<(), Error> {
        self.records.lock().unwrap()[self.index].extend_from_slice(&self.buf.output()[..n]);
        Ok(())
    }
    fn await_input(&mut self, _: NextTimeout) -> std::result::Result<bool, Error> {
        let n = self.response.read(self.buf.input_append_buf())?;
        self.buf.input_appended(n);
        Ok(n > 0)
    }
    fn is_open(&mut self) -> bool {
        true
    }
    fn is_tls(&self) -> bool {
        true
    }
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixture.json")).unwrap()
}
fn attempt() -> Attempt {
    Attempt {
        state: "state-value".into(),
        nonce: "test-nonce".into(),
        verifier: "verifier".into(),
        redirect: "http://127.0.0.1:41913/auth/callback".into(),
        host: "urn:uuid:00000000-0000-4000-8000-000000000000".into(),
        existing: None,
    }
}
fn discovery_reply(m: &Mock) {
    m.json(DISCOVERY,json!({"issuer":ISSUER,"jwks_uri":"https://auth.openai.com/test-keys","revocation_endpoint":"https://auth.openai.com/revoke"}));
}

#[test]
fn sign_in_and_turn_use_the_registered_plan() {
    let mock = Mock::default();
    let root =
        std::env::temp_dir().join(format!("connectome-plan-test-{}", B64.encode(random::<16>().unwrap())));
    std::fs::create_dir(&root).unwrap();
    let (hub, inbox) = mpsc::channel();
    let app: &'static App = Box::leak(Box::new(App {
        root: root.clone(),
        addr: "localhost:8000".into(),
        https: None,
        agent: mock.agent(),
        logins: Default::default(),
        upstream: String::new(),
        mcp: vec![],
        mcp_config: None,
        bash: false,
        limit: TIMEOUT,
        schedule_gap: 300,
        mcp_key: Default::default(),
        hub,
    }));
    let path = app.settings_path();
    settings::write(&path, &Settings::first()).unwrap();
    let oauth = attempt();
    let token = fixture();
    mock.json(TOKEN,json!({"token_type":"Bearer","access_token":"first-access","refresh_token":"first-refresh","id_token":token["jwt"],"expires_in":3600,"scope":SCOPES}));
    discovery_reply(&mock);
    mock.json("https://auth.openai.com/test-keys", token["jwks"].clone());
    mock.json(&format!("{API}/models"),json!({"models":[{"visibility":"hide","slug":"hidden"},{"visibility":"list","slug":"model-a","display_name":"Model A","supported_reasoning_levels":[{"effort":"low"},{"effort":"high"}]}]}));
    oauth
        .finish(
            &app.agent,
            &params("state=state-value&code=example-code&client_id=test-client").unwrap(),
            &path,
        )
        .unwrap();
    let name = "ChatGPT (tester@example.test)";
    let all = app.settings().unwrap();
    let account = &all.providers[name];
    let session_id = account.chatgpt.as_ref().unwrap().session_id("chat");
    assert_eq!(account.models, vec!["model-a"]);
    assert_eq!(account.chatgpt.as_ref().unwrap().shown()["efforts"]["model-a"], json!(["low", "high"]));
    // A stale tab must not check the account that now has the same provider name.
    let mut reconnected = account.chatgpt.clone().unwrap();
    let connection = reconnected.shown()["limits_id"].clone();
    reconnected.grant.as_mut().unwrap().id_token = "different-login".into();
    let other = reconnected.shown()["limits_id"].clone();
    assert_ne!(connection, other);
    let error = route(app, "limits", &json!({"provider":name,"connection":other})).unwrap_err();
    assert!(error.contains("connection changed"));
    let public = all.shown().to_string();
    for secret in ["first-access", "first-refresh", "test-client", token["jwt"].as_str().unwrap()] {
        assert!(!public.contains(secret));
    }
    let requests = mock.requests.lock().unwrap();
    let first = String::from_utf8_lossy(&requests[0]);
    assert!(first.contains("client_id=test-client") && first.contains("code_verifier=verifier"));
    assert!(
        String::from_utf8_lossy(&requests[3]).to_lowercase().contains("authorization: bearer first-access")
    );
    drop(requests);

    let mut all = all;
    all.preset(&json!({"name":"coding", "from":"default", "set":{"provider":name,"model":"model-a","reasoning_effort":"high"}})).unwrap();
    let mut profile = all.presets["coding"].clone();
    std::fs::create_dir(root.join("chat")).unwrap();
    profile.config.head_window_tokens = 0.0;
    profile.config.recent_window_tokens = 0.0;
    profile.config.target_chunk_tokens = 90.0;
    profile.config.l1_holdback_chunks = 0;
    profile.config.min_chunk_chars = 0;
    settings::write(&app.profile_path("chat"), &profile).unwrap();
    std::thread::spawn(move || crate::hub::hub(app, inbox));
    let (events, watch) = mpsc::channel();
    app.ask_session("chat", |reply| Msg::Follow(crate::hub::Follower { index: 0, events }, reply));
    let session = app.session("chat");
    let stream = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi\"}]}],\"usage\":{\"input_tokens\":13,\"output_tokens\":1}}}\n\n";
    let call = json!({"type":"response.completed","response":{"output":[{"type":"function_call","namespace":"connectome","name":"ask_user","call_id":"call_123","arguments":"{}"}]}});
    let dropped = [
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_saved","encrypted_content":"opaque-test","summary":[]}}),
        json!({"type":"response.output_text.delta","output_index":1,"delta":"Checking."}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"message","phase":"commentary","content":[{"type":"output_text","text":"Checking."}]}}),
        json!({"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","namespace":"connectome","name":"ask_user","call_id":"never_execute","arguments":"{}"}}),
        json!({"type":"response.output_text.delta","output_index":3,"delta":"abandoned draft"}),
    ].map(|e| format!("data: {e}\n\n")).concat();
    mock.reply_with_headers(&format!("{API}/responses"), 200, "X-Codex-Turn-State: first\r\n", &dropped);
    mock.reply_with_headers(&format!("{API}/responses"), 200, "X-Codex-Turn-State: later\r\n", &format!("data: {call}\n\n"));
    for _ in 0..24 {
        mock.reply(&format!("{API}/responses"), 200, stream);
    }
    let mut asked = 0;
    let mut retries = 0;
    for turn in 0..3 {
        if turn == 2 {
            app.ask_session("chat", |reply| Msg::Tune(json!({"reasoning_effort":null}), reply)).unwrap();
        }
        let first_request = mock.requests.lock().unwrap().len();
        let job =
            app.ask_session("chat", |reply| Msg::Job(Job::Say { text: Some("hello ".repeat(200)) }, reply));
        loop {
            match watch.recv_timeout(Duration::from_secs(5)).unwrap().1 {
                Event::Done(id) if id == job => break,
                Event::End(Some(e)) => panic!("turn failed: {e}"),
                Event::Retry { .. } => retries += 1,
                Event::Approve(call) => {
                    asked += 1;
                    app.ask_session("chat", |reply| Msg::Approve {
                        id: call.id,
                        answer: "deny".into(),
                        given: Value::Null,
                        reply,
                    })
                    .unwrap();
                }
                _ => {}
            }
        }
        let requests = mock.requests.lock().unwrap();
        if turn == 0 {
            let retried = String::from_utf8_lossy(&requests[first_request + 1]);
            assert_eq!(retried.matches("opaque-test").count(), 1);
            assert_eq!(retried.matches("Checking.").count(), 1);
            assert!(retried.contains("\"phase\":\"commentary\""));
            assert!(!retried.contains("never_execute") && !retried.contains("abandoned draft"));
            let next = requests[first_request + 2..]
                .iter()
                .map(|r| String::from_utf8_lossy(r))
                .find(|s| !s.contains("\"tool_choice\":\"none\""))
                .expect("follow-up after tool results");
            assert_eq!(next.matches("opaque-test").count(), 1);
            assert!(next.contains("call_123"));
        }
        assert!(!requests[first_request..].is_empty());
        for (step, wire) in requests[first_request..].iter().enumerate() {
            let body = String::from_utf8_lossy(wire);
            let headers = body.split_once("\r\n\r\n").unwrap().0;
            let header = |name: &str| headers.lines().filter_map(|line| line.split_once(':'))
                .find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, value)| value.trim());
            assert_eq!(header("session-id"), Some(session_id.as_str()));
            assert!(body.contains(&format!("\"prompt_cache_key\":\"{session_id}\"")));
            let follow_up = turn == 0 && step > 0 && !body.contains("\"tool_choice\":\"none\"");
            assert_eq!(header("x-codex-turn-state"), follow_up.then_some("first"));
            if turn == 2 {
                assert!(!body.contains("\"reasoning\":"));
            } else {
                assert!(body.contains("\"reasoning\":{\"effort\":\"high\"}"));
            }
            assert!(!body.contains("\"output_config\":"));
        }
    }
    assert_eq!(asked, 1);
    assert_eq!(retries, 1);
    mock.responses.lock().unwrap().clear();
    let log = session.last("messages").unwrap();
    assert_eq!(log["participant"], "assistant");
    assert_eq!(log["content"][0]["text"], "Hi");
    assert!(session.count("layer1") > 0, "expected a model-written memory");
    let report = crate::plan_usage::report(app).unwrap();
    let row = &report["sessions"][0];
    assert_eq!(row["name"], "chat");
    let id = row["account"].as_str().unwrap();
    assert_eq!(report["accounts"][id]["provider"], name);
    assert_eq!(row["all"], row["week"]);
    assert!(row["all"]["requests"].as_u64().unwrap() > 3);
    assert_eq!(row["all"]["unpriced"], row["all"]["requests"]);
    let total = session.last("costs").unwrap()["total"].clone();
    assert_eq!(row["all"]["input"], total["reply"]["input"].as_f64().unwrap() + total["memories"]["input"].as_f64().unwrap());
    for secret in ["first-access", "first-refresh", "test-client", token["jwt"].as_str().unwrap()] {
        assert!(!report.to_string().contains(secret));
    }
    let records = mock.requests.lock().unwrap();
    let bodies: Vec<_> = records[4..].iter().map(|r| String::from_utf8_lossy(r)).collect();
    assert!(
        bodies
            .iter()
            .all(|s| s.contains("\"store\":false") && s.contains("\"input\":[") && !s.contains("max_tokens"))
    );
    assert!(bodies.iter().any(|s| s.contains("\"tool_choice\":\"none\"")));
    assert!(bodies.iter().any(|s| s.contains("\"function_call_output\"") && s.contains("call_123")));
    drop(records);
    // Hosted search streams the report separately and can return an empty final output.
    // Its tokens belong to the search model even when a different provider runs the session.
    let mut searches = all.clone();
    searches.search = Some(name.into());
    searches.providers.get_mut(name).unwrap().models.push("gpt-6-luna".into());
    settings::write(&path, &searches).unwrap();
    let item = json!({"type":"response.output_item.done","item":{"type":"message","content":[{"text":"Result"}]}});
    let done = json!({"type":"response.completed","response":{"output":[],"usage":{
        "input_tokens":1000000,"input_tokens_details":{"cached_tokens":900000},"output_tokens":10000}}});
    let events = format!("data: {item}\n\ndata: {done}\n\n");
    let prompt = crate::costs::prompted(&session);
    let before = session.count("costs");
    let web = crate::tools::search::toolbox(app, "chat", &searches);
    let call = json!({"id":"call","name":"web_search","input":{"query":"private test query"}});
    mock.reply(&format!("{API}/responses"), 200, &events);
    let result = web.call(&call, &|| false);
    assert_eq!(result["content"], "Result");
    assert_eq!(session.count("costs"), before + 1);
    assert_eq!(crate::costs::prompted(&session), prompt);
    let cost = session.last("costs").unwrap();
    assert_eq!(cost["for"], "search");
    assert_eq!(cost["total"]["reply"], total["reply"]);
    assert_eq!(cost["chatgpt"][0]["model"], "gpt-6-luna");
    assert_eq!(cost["chatgpt"][0]["account"], id);
    for private in ["private test query", "first-access", "tester@example.test"] {
        assert!(!cost.to_string().contains(private));
    }
    let tracked = crate::plan_usage::report(app).unwrap();
    assert_eq!(tracked["sessions"][0]["week"]["search"], 0.6);
    assert_eq!(tracked["sessions"][0]["week"]["cached"], 900000.);
    mock.reply(&format!("{API}/responses"), 200, "data: {\"type\":\"response.completed\"}\n\n");
    assert_eq!(web.call(&call, &|| false)["isError"], true);
    assert_eq!(session.count("costs"), before + 1);

    std::fs::create_dir(root.join("other")).unwrap();
    settings::write(&app.profile_path("other"), &searches.presets["default"]).unwrap();
    let request = json!({"id":2,"method":"tools/call","params":{"name":"web_search","arguments":call["input"]}});
    mock.reply(&format!("{API}/responses"), 200, &events);
    let answer = crate::claude_mcp::answer(app, "other", &request).unwrap();
    assert_eq!(answer["result"]["content"][0]["text"], "Result");
    let other = app.session("other");
    assert_eq!(other.count("costs"), 1);
    assert_eq!(crate::costs::prompted(&other), None);
    let tracked = crate::plan_usage::report(app).unwrap();
    let other_row = tracked["sessions"].as_array().unwrap().iter().find(|r| r["name"] == "other").unwrap();
    assert_eq!(other_row["account"], id);
    assert_eq!(other_row["all"]["search"], 0.6);
    assert_eq!(other_row["all"]["requests"], 1);

    // Two parallel MCP requests must allocate distinct cost ids and keep both totals.
    for _ in 0..2 { mock.reply(&format!("{API}/responses"), 200, &events); }
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let answer = crate::claude_mcp::answer(app, "other", &request).unwrap();
                assert_eq!(answer["result"]["content"][0]["text"], "Result");
            });
        }
    });
    assert_eq!(other.count("costs"), 3);
    assert_eq!(other.last("costs").unwrap()["total"]["search"]["input"], 3000000);

    // Import through the create route, then send a real worker turn on the selected preset.
    settings::write(&path, &all).unwrap();
    let share_url = "https://chatgpt.com/share/12345678-1234-1234-1234-123456789abc";
    let shared = json!({"linear_conversation":[{"message":{"author":{"role":"user"},"content":{"content_type":"text","parts":["Original question"]}}},{"message":{"author":{"role":"assistant"},"content":{"content_type":"text","parts":["Original reply"]}}}]});
    let create = json!({"name":"imported","preset":"coding","import_from":share_url});
    mock.reply(share_url, 404, "");
    assert!(crate::api::create(app, &create).is_err() && !root.join("imported").exists());
    mock.reply(share_url, 503, "");
    mock.reply(share_url, 200, &format!("<script id=\"__NEXT_DATA__\">{shared}</script>"));
    let made = crate::api::create(app, &create).unwrap();
    assert_eq!(made["messages"], 2);
    assert_eq!(made["settings"]["provider"], name);
    assert!(crate::api::create(app, &create).is_err());
    let last_fetch = mock.requests.lock().unwrap().last().unwrap().clone();
    assert!(!String::from_utf8_lossy(&last_fetch).to_lowercase().contains("authorization:"));
    mock.reply(&format!("{API}/responses"), 200, stream);
    let (events, imported) = mpsc::channel();
    app.ask_session("imported", |reply| Msg::Follow(crate::hub::Follower { index: 0, events }, reply));
    let job =
        app.ask_session("imported", |reply| Msg::Job(Job::Say { text: Some("My follow-up".into()) }, reply));
    loop {
        match imported.recv_timeout(Duration::from_secs(5)).unwrap().1 {
            Event::Done(id) if id == job => break,
            Event::End(Some(e)) => panic!("imported turn failed: {e}"),
            _ => {}
        }
    }
    let request = mock.requests.lock().unwrap().last().unwrap().clone();
    let input = String::from_utf8_lossy(&request);
    assert!(!input.contains(&session_id));
    assert!(input.find("Original question").unwrap() < input.find("Original reply").unwrap());
    assert!(input.find("Original reply").unwrap() < input.find("My follow-up").unwrap());
    // A page that missed the live error can read it after Done or a server restart.
    let failure = "interrupted";
    std::fs::create_dir(root.join(failure)).unwrap();
    settings::write(&app.profile_path(failure), &profile).unwrap();
    let terminal = json!({"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"Plan limit reached"}}});
    mock.reply(&format!("{API}/responses"), 200, &format!("data: {terminal}\n\n"));
    let (events, finished) = mpsc::channel();
    app.ask_session(failure, |reply| Msg::Follow(crate::hub::Follower { index: 0, events }, reply));
    let job = app.ask_session(failure, |reply| Msg::Job(Job::Say { text: Some("hello".into()) }, reply));
    while !matches!(finished.recv_timeout(Duration::from_secs(5)).unwrap().1, Event::Done(id) if id == job) {}
    let (running, _, error) = app.ask_session(failure, Msg::Status);
    assert!(!running && error.as_deref().unwrap().contains("Plan limit reached"));
    std::fs::create_dir(root.join("reopened")).unwrap();
    std::fs::copy(app.turn_status_path(failure), app.turn_status_path("reopened")).unwrap();
    assert_eq!(app.ask_session("reopened", Msg::Status).2, error);
    // A request ChatGPT blocks is answered with a "." from the user and asked again, three times in a row at most.
    let blocked = json!({"type":"error","error":{"code":"invalid_request_error","message":"Request blocked."}});
    let blocked = format!("data: {blocked}\n\n");
    let mut unchunked = profile.clone();
    unchunked.config.target_chunk_tokens = 1e9; // no memory forms after the turn, so its requests are only the turn's
    let turn = |name: &str| {
        std::fs::create_dir(root.join(name)).unwrap();
        settings::write(&app.profile_path(name), &unchunked).unwrap();
        let (events, heard) = mpsc::channel();
        app.ask_session(name, |reply| Msg::Follow(crate::hub::Follower { index: 0, events }, reply));
        let job = app.ask_session(name, |reply| Msg::Job(Job::Say { text: Some("Is the empty set a subset of every set?".into()) }, reply));
        let (mut retries, mut ended) = (0, None);
        loop {
            match heard.recv_timeout(Duration::from_secs(5)).unwrap().1 {
                Event::Retry { why, .. } if why.contains("Request blocked") => retries += 1,
                Event::End(why) => ended = Some(why),
                Event::Done(id) if id == job => break,
                _ => {}
            }
        }
        let said: Vec<String> = app.session(name).span("messages", 0, app.session(name).count("messages") - 1)
            .filter(|m| m["participant"] == "user").filter_map(|m| m["content"][0]["text"].as_str().map(str::to_string)).collect();
        (retries, ended.unwrap(), said)
    };
    for _ in 0..2 { mock.reply(&format!("{API}/responses"), 200, &blocked); }
    mock.reply(&format!("{API}/responses"), 200, stream);
    let (retries, ended, said) = turn("nudged");
    assert_eq!((retries, ended), (2, None));
    assert_eq!(said[said.len() - 2..], [".".to_string(), ".".to_string()]);
    for _ in 0..4 { mock.reply(&format!("{API}/responses"), 200, &blocked); }
    let (retries, ended, said) = turn("stubborn");
    assert_eq!(retries, 3);
    assert!(ended.as_deref().is_some_and(|e| e.contains("Request blocked")), "{ended:?}");
    assert_eq!(said.iter().filter(|t| *t == ".").count(), 3);
    let refresh_index = mock.requests.lock().unwrap().len();
    // Two sessions near expiry must spend the rotating refresh token just once.
    settings::change_global(&path, |all| {
        all.providers.get_mut(name).unwrap().chatgpt.as_mut().unwrap().grant.as_mut().unwrap().expires_at = 0;
        Ok(())
    })
    .unwrap();
    mock.json(TOKEN,json!({"token_type":"Bearer","access_token":"second-access","refresh_token":"second-refresh","expires_in":3600}));
    let plan = Plan::new(app, name);
    std::thread::scope(|s| {
        let read = || plan.access(&app.agent, None).unwrap();
        let r = s.spawn(read);
        assert_eq!(read(), "second-access");
        assert_eq!(r.join().unwrap(), "second-access");
    });
    assert!(
        String::from_utf8_lossy(&mock.requests.lock().unwrap()[refresh_index])
            .contains("refresh_token=first-refresh")
    );
    assert_eq!(plan.access(&app.agent, Some("first-access")).unwrap(), "second-access");
    discovery_reply(&mock);
    mock.reply("https://auth.openai.com/revoke", 200, "");
    disconnect(app, name).unwrap();
    assert!(plan.access(&app.agent, None).is_err());
    let saved = std::fs::read_to_string(&path).unwrap();
    assert!(saved.contains("test-client") && !saved.contains("second-refresh"));
    assert!(mock.responses.lock().unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn login_binds_the_callback_and_signed_identity() {
    let oauth = attempt();
    let url = oauth.authorize();
    let q = params(url.split_once('?').unwrap().1).unwrap();
    assert_eq!(q["client_id"], DYNAMIC);
    assert_eq!(q["scope"], SCOPES);
    assert_eq!(q["code_challenge_method"], "S256");
    assert_eq!(q["code_challenge"], B64.encode(digest::digest(&digest::SHA256, b"verifier")));
    let mock = Mock::default();
    for raw in ["state=wrong&code=x", "state=state-value&error=access_denied", "state=state-value&code=x"] {
        assert!(oauth.finish(&mock.agent(), &params(raw).unwrap(), Path::new("unused")).is_err());
    }
    assert!(params("state=one&state=two").is_err());
    let f = fixture();
    let jwt = f["jwt"].as_str().unwrap();
    let verify = |j, c, n, t| claims(j, &f["jwks"], c, Some(n), t);
    assert!(verify(jwt, "test-client", "test-nonce", now()).is_ok());
    assert!(verify(jwt, "another-client", "test-nonce", now()).is_err());
    assert!(verify(jwt, "test-client", "different-nonce", now()).is_err());
    assert!(verify(jwt, "test-client", "test-nonce", 4102444800).is_err());
    let damaged = format!(
        "{}.{}.{}",
        jwt.split('.').next().unwrap(),
        B64.encode(b"{}"),
        jwt.split('.').next_back().unwrap()
    );
    assert!(verify(&damaged, "test-client", "test-nonce", now()).is_err());
}
