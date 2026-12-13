//! The web_search tool, asking what settings.json's `search` names: a SearXNG server
//! (https://docs.searxng.org), by its address, through its JSON API (GET {base}/search?q=…&format=json,
//! which the server's settings.yml allows by listing json in search.formats), its results given back
//! as text: each page's title, address, date when known, and excerpt, one search every GAP at most,
//! across all sessions, a call waiting for its turn; or a ChatGPT account, by its provider's name,
//! whose fast model (MODEL) searches with OpenAI's hosted web search and reports what it found, with
//! its sources, on the account's plan.

use super::{Outcome, Stopped, Tool, Toolbox, POLL};
use crate::{chatgpt::{Plan, API}, context::NO_SEARCH, costs::{self, For}, hub::{Event, Msg, Routed}, llm::Usage, plan_usage::Meter, settings::Settings, App};
use connectome::{json::{self, Json, Value}, obj};
use std::{io::{BufRead, BufReader}, sync::Mutex, time::{Duration, Instant}};

/// The least time between two searches, whichever sessions make them.
const GAP: Duration = Duration::from_secs(10);

/// When the next search may go; None before the first.
static NEXT: Mutex<Option<Instant>> = Mutex::new(None);

/// The most results a call may ask for: SearXNG's first page.
const MOST: u64 = 20;

/// The ChatGPT models a search asks, the first the account lists: fast, and Codex's own fast model.
const MODELS: [&str; 2] = ["gpt-6-luna", "gpt-5.6-luna"];

/// web_search as settings.json's `search` has it (unavailable without one), a call given app.limit.
pub fn toolbox(app: &App, name: &str, all: &Settings) -> Toolbox {
    let Some(search) = all.search.clone() else { return unavailable(NO_SEARCH) };
    let (agent, limit) = (app.agent.clone(), app.limit);
    if search.starts_with("http://") || search.starts_with("https://") {
        return Toolbox(vec![Tool { definition: definition(), asks: true, run: Box::new(move |input, stopped| search_searxng(&search, &agent, limit, input, stopped)) }]);
    }
    let Some(models) = all.providers.get(&search).filter(|p| p.chatgpt.is_some()).map(|p| &p.models) else {
        return unavailable(&format!("settings.json's search, {search}, is neither a SearXNG server's address nor a ChatGPT account's provider"));
    };
    let Some(model) = MODELS.iter().find(|m| models.iter().any(|n| n == *m)).map(|m| m.to_string()).or_else(|| models.first().cloned()) else {
        return unavailable(&format!("the ChatGPT account {search} lists no models: sign in again in Settings"));
    };
    let plan = Plan::new(app, &search);
    // The calling session can be on any provider. Attribute only the search
    // request to this ChatGPT connection and keep usage out of the tool result.
    let (session, name, hub) = (app.session(name), name.to_owned(), app.hub.clone());
    Toolbox(vec![Tool { definition: definition(), asks: true, run: Box::new(move |input, stopped| {
        let mut used = Usage::default();
        let result = search_chatgpt(&plan, &model, &agent, limit, input, stopped, &mut used);
        if let Some(account) = plan.usage_id.get() {
            let mut meter = Meter::from(used);
            meter.record(account, &model, used);
            if let Some(spent) = costs::spend(&session, For::Search, meter, None, None, vec![]) {
                let _ = hub.send(Routed::To(name.clone(), Msg::Event(Event::Spent(spent))));
            }
        }
        result
    }) }])
}

/// web_search where there's no server to ask (super::unavailable).
pub fn unavailable(why: &str) -> Toolbox { super::unavailable(definition(), why.into()) }

fn definition() -> Value {
    let count = format!("How many results, at most (10 by default, up to {MOST})");
    let properties = obj! {"query" => obj! {"type" => "string", "description" => "What to search for"}, "count" => obj! {"type" => "integer", "description" => count}};
    let description = "Search the web, and get the pages found: each one's title, address, date when known, and an excerpt.";
    obj! {"name" => "web_search", "description" => description, "input_schema" => obj! {"type" => "object", "properties" => properties, "required" => vec!["query"]}}
}

/// The time a search asked for at `now` goes, the next free one, taken: the one after it is GAP later.
fn slot(next: &mut Option<Instant>, now: Instant) -> Instant {
    let at = next.map_or(now, |next| next.max(now));
    *next = Some(at + GAP);
    at
}

fn search_searxng(base: &str, agent: &ureq::Agent, limit: Duration, input: &Value, stopped: Stopped) -> Outcome {
    let query = input["query"].as_str().filter(|q| !q.trim().is_empty()).ok_or("web_search needs a query")?;
    let at = slot(&mut NEXT.lock().unwrap_or_else(|e| e.into_inner()), Instant::now());
    while let Some(left) = at.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) {
        if stopped() { return Err(crate::work::STOPPED.into()) }
        std::thread::sleep(left.min(POLL));
    }
    let count = input["count"].as_u64().unwrap_or(10).clamp(1, MOST) as usize;
    let url = format!("{}/search", base.trim_end_matches('/'));
    let failed = |why: String| Value::from(format!("web_search at {url}: {why}"));
    let asked = agent.get(&url).query("q", query).query("format", "json").config().timeout_global(Some(limit)).build();
    let response = asked.call().map_err(|e| failed(e.to_string()))?;
    let status = response.status().as_u16();
    let text = response.into_body().read_to_string().map_err(|e| failed(e.to_string()))?;
    match status {
        200 => {}
        403 => return Err(failed("the server doesn't answer in JSON: its settings.yml must list json in search.formats".into())),
        _ => return Err(failed(format!("HTTP {status}"))),
    }
    let found = json::parse(text.as_bytes()).map_err(failed)?;
    let pages: Vec<String> = found["results"].arr().iter().take(count).enumerate().map(|(i, page)| {
        let date = page["publishedDate"].as_str().map(|d| format!("{} · ", d.get(..10).unwrap_or(d))).unwrap_or_default();
        format!("{}. {}\n{}\n{date}{}", i + 1, page["title"].as_str().unwrap_or(""), page["url"].as_str().unwrap_or(""), page["content"].as_str().unwrap_or("").trim())
    }).collect();
    Ok(if pages.is_empty() { format!("nothing found for {query}") } else { pages.join("\n\n") }.into())
}

/// A search by `model` on the ChatGPT account `plan`: OpenAI's hosted web search, at low effort, its
/// report and sources given back as text (found). A token the API refuses is renewed once.
fn search_chatgpt(plan: &Plan, model: &str, agent: &ureq::Agent, limit: Duration, input: &Value, stopped: Stopped, used: &mut Usage) -> Outcome {
    let query = input["query"].as_str().filter(|q| !q.trim().is_empty()).ok_or("web_search needs a query")?;
    let count = input["count"].as_u64().unwrap_or(10).clamp(1, MOST);
    let failed = |why: String| Value::from(format!("web_search through ChatGPT: {why}"));
    let ask = format!("Search the web for: {query}\n\nReport what the search finds that bears on it, from up to {count} sources: for each, its title, address, date \
        when known, and what it says, in its own terms. Say only what the sources say; if they disagree, say so; if nothing relevant turns up, say that.");
    let body = obj! {"model" => model, "stream" => true, "store" => false, "tools" => vec![obj! {"type" => "web_search"}], "reasoning" => obj! {"effort" => "low"},
        "input" => vec![obj! {"role" => "user", "content" => vec![obj! {"type" => "input_text", "text" => ask}]}]};
    let (mut token, mut renewed) = (plan.access(agent, None).map_err(failed)?, false);
    let response = loop {
        let request = agent.post(format!("{API}/responses")).header("Authorization", format!("Bearer {token}")).header("Content-Type", "application/json").header("Accept", "text/event-stream");
        let response = request.config().timeout_global(Some(limit)).http_status_as_error(false).build().send(json::to_string(&body)).map_err(|e| failed(e.to_string()))?;
        match response.status().as_u16() {
            401 if !renewed => (token, renewed) = (plan.access(agent, Some(&token)).map_err(failed)?, true),
            200 => break response,
            status => {
                let error = json::parse(response.into_body().read_to_string().unwrap_or_default().as_bytes()).unwrap_or_default();
                return Err(failed(format!("HTTP {status}: {}", error["error"]["message"].as_str().unwrap_or("the request failed"))));
            }
        }
    };
    // each item as it's done (a completed response that offered a hosted tool lists none)
    let mut items = vec![];
    for line in BufReader::new(response.into_body().into_reader()).lines() {
        if stopped() { return Err(crate::work::STOPPED.into()) }
        let line: String = line.map_err(|e| failed(e.to_string()))?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        let event = json::parse(data.as_bytes()).unwrap_or_default();
        // A terminal event can contain usage even with no report or an empty output array.
        if matches!(event["type"].as_str(), Some("response.completed" | "response.incomplete" | "response.failed")) {
            *used = crate::responses::counted(&event["response"]);
        }
        match event["type"].as_str() {
            Some("response.output_item.done") => items.push(event["item"].clone()),
            Some("response.failed" | "error") => {
                let error = if event["type"] == "error" { &event["error"] } else { &event["response"]["error"] };
                return Err(failed(error["message"].as_str().unwrap_or("the search failed").into()));
            }
            Some("response.completed" | "response.incomplete") => break,
            _ => {}
        }
    }
    found(&items).ok_or_else(|| failed(format!("no report came back for {query}")))?
}

/// What a ChatGPT search's output `items` found, as text: its report, then the pages it cites, each
/// once, without the ?utm_source=openai OpenAI adds; None without a report.
fn found(items: &[Value]) -> Option<Outcome> {
    let parts = items.iter().filter(|i| i["type"] == "message").flat_map(|i| i["content"].arr().iter());
    let (mut report, mut cited): (Vec<&str>, Vec<(String, String)>) = (vec![], vec![]);
    for part in parts {
        report.extend(part["text"].as_str());
        for a in part["annotations"].arr().iter().filter(|a| a["type"] == "url_citation") {
            let url = a["url"].as_str().unwrap_or("").replace("?utm_source=openai", "").replace("&utm_source=openai", "");
            if !url.is_empty() && !cited.iter().any(|(u, _)| *u == url) { cited.push((url, a["title"].as_str().unwrap_or("").to_string())) }
        }
    }
    let report = report.join("\n\n");
    if report.trim().is_empty() { return None }
    let sources: Vec<String> = cited.iter().enumerate().map(|(i, (url, title))| format!("{}. {title}\n{url}", i + 1)).collect();
    Some(Ok(if sources.is_empty() { report } else { format!("{report}\n\nSources:\n{}", sources.join("\n")) }.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn searches_go_a_gap_apart() {
        let (mut next, t) = (None, Instant::now());
        assert_eq!([slot(&mut next, t), slot(&mut next, t), slot(&mut next, t + GAP / 2)], [t, t + GAP, t + GAP * 2]);
        assert_eq!(slot(&mut next, t + GAP * 10), t + GAP * 10); // after a lull, at once
    }

    #[test]
    fn a_chatgpt_search_gives_its_report_and_sources() {
        let cite = |url: &str, title: &str| obj! {"type" => "url_citation", "url" => url, "title" => title};
        let message = obj! {"type" => "message", "content" => vec![obj! {"type" => "output_text", "text" => "Rust 1.100 is out.",
            "annotations" => vec![cite("https://blog.rust-lang.org/?utm_source=openai", "Rust Blog"), cite("https://blog.rust-lang.org/", "again"), cite("https://x.org/a?b=1&utm_source=openai", "X")]}]};
        let items = [obj! {"type" => "web_search_call", "status" => "completed"}, message];
        let told = found(&items).unwrap().unwrap();
        assert_eq!(told.as_str().unwrap(), "Rust 1.100 is out.\n\nSources:\n1. Rust Blog\nhttps://blog.rust-lang.org/\n2. X\nhttps://x.org/a?b=1");
        assert!(found(&[obj! {"type" => "web_search_call"}]).is_none());
    }
}
