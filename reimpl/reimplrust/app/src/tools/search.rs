//! The web_search tool: a query asked of a SearXNG server (https://docs.searxng.org) through its JSON
//! API (GET {base}/search?q=…&format=json, which the server's settings.yml allows by listing json in
//! search.formats), its results given back as text: each page's title, address, date when known, and
//! excerpt. Searches go one every GAP at most, across all sessions: a call waits for its turn.

use super::{Outcome, Stopped, Tool, Toolbox, POLL};
use connectome::{json::{self, Json, Value}, obj};
use std::{sync::Mutex, time::{Duration, Instant}};

/// The least time between two searches, whichever sessions make them.
const GAP: Duration = Duration::from_secs(10);

/// When the next search may go; None before the first.
static NEXT: Mutex<Option<Instant>> = Mutex::new(None);

/// The most results a call may ask for: SearXNG's first page.
const MOST: u64 = 20;

/// web_search on the SearXNG server at `base`, asked through `agent`, a call given `limit`.
pub fn tool(base: String, agent: ureq::Agent, limit: Duration) -> Toolbox {
    Toolbox(vec![Tool { definition: definition(), asks: true, run: Box::new(move |input, stopped| search(&base, &agent, limit, input, stopped)) }])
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

fn search(base: &str, agent: &ureq::Agent, limit: Duration, input: &Value, stopped: Stopped) -> Outcome {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn searches_go_a_gap_apart() {
        let (mut next, t) = (None, Instant::now());
        assert_eq!([slot(&mut next, t), slot(&mut next, t), slot(&mut next, t + GAP / 2)], [t, t + GAP, t + GAP * 2]);
        assert_eq!(slot(&mut next, t + GAP * 10), t + GAP * 10); // after a lull, at once
    }
}
