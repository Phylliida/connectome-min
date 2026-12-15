//! Saved sets of tiles, shared by the server's browsers (tiles.js). A layout is a tree of rows and
//! columns with relative sizes, whose leaves are empty or name a session. A session may be missing
//! (its directory was moved). The page offers to replace it, never trying to open it.
use crate::{api::named, settings, App};
use connectome::{json::{Json, Value}, obj};
use std::collections::HashSet;

pub const LIMIT: usize = 25;

pub fn layouts(app: &App) -> Result<Value, String> {
    let path = app.root.join("tiles.json");
    if !path.exists() { return Ok(obj! {"revision" => 0, "layouts" => Value::Array(vec![])}) }
    let saved = settings::read(&path)?;
    validate(&saved)?;
    Ok(saved)
}

/// Only the hub writes the file. A page open while another edits won't overwrite those edits.
pub fn save(app: &App, mut updated: Value) -> Result<Value, String> {
    validate(&updated)?;
    let revision = layouts(app)?["revision"].u64();
    if updated["revision"] != revision { return Err("The layouts changed on another page. Reload before editing.".into()) }
    updated["revision"] = (revision + 1).into();
    settings::write(&app.root.join("tiles.json"), &updated)?;
    Ok(updated)
}

fn validate(saved: &Value) -> Result<(), String> {
    let mut names = HashSet::new();
    for layout in saved["layouts"].as_array().ok_or("expected a list of layouts")? {
        let name = layout["name"].as_str().filter(|n| !n.trim().is_empty() && n.len() <= 160).ok_or("give each layout a name")?;
        if !names.insert(name) { return Err(format!("there's a layout called {name} already")) }
        if count(&layout["root"], &mut HashSet::new())? > LIMIT { return Err(format!("a layout holds up to {LIMIT} tiles")) }
    }
    Ok(())
}

fn count<'a>(node: &'a Value, sessions: &mut HashSet<&'a str>) -> Result<usize, String> {
    if node.get("items").is_none() {
        match node.get("session") {
            Some(Value::Null) => return Ok(1),
            Some(Value::String(s)) if named(s) && sessions.insert(s) => return Ok(1),
            _ => return Err("a tile needs a valid session that isn't in this layout already, or null".into()),
        }
    }
    let (items, sizes) = (node["items"].arr(), node["sizes"].arr());
    if !matches!(node["axis"].as_str(), Some("x" | "y")) || items.len() < 2 || items.len() != sizes.len()
        || !sizes.iter().all(|n| n.as_f64().is_some_and(|s| s > 0.0 && s <= LIMIT as f64)) {
        return Err("a split needs a direction and a positive size for each part".into());
    }
    items.iter().map(|item| count(item, sessions)).sum()
}
