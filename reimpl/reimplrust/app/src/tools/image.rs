//! The read_image tool: an image in the workspace, a board or /tmp, for sessions whose model takes
//! images (their `images` setting). Only absolute paths can opt into /tmp. As with edit, a command
//! in bash's sandbox reads the file; no new directories are bound for this tool. It takes what both the Messages API and llama.cpp's
//! server take, PNG, JPEG and GIF (not WebP, which llama.cpp can't read) of up to MOST bytes: an image
//! a provider refuses would fail every request after it. A call asks first.

use super::{edit::{inside, Files}, Outcome, Stopped, Tool, Toolbox};
use crate::settings::Sandbox;
use base64::{engine::general_purpose::STANDARD, Engine};
use connectome::{blocks::{At, Block}, json::{Json, Value}, obj};
use ring::digest::{digest, SHA256};
use std::{collections::HashMap, path::{Path, PathBuf}, time::Duration};

/// The largest file read_image takes: the Messages API takes images of up to 5 MB in base64.
const MOST: usize = 5 * 1024 * 1024 / 4 * 3;

/// read_image in `dir` and the folders `also` (a session's boards), in `sandbox` if given (bubblewrap,
/// so Linux only: elsewhere read_image is unavailable), a call's command there killed past `limit`.
pub fn tool(dir: PathBuf, also: Vec<PathBuf>, limit: Duration, sandbox: Option<Sandbox>) -> Toolbox {
    if sandbox.is_some() && !cfg!(target_os = "linux") {
        return unavailable("its sandbox is bubblewrap, which runs only on Linux");
    }
    let files = Files { dir, also, limit, sandbox };
    Toolbox(vec![Tool { definition: definition(), asks: true, run: Box::new(move |input, stopped| read_image(&files, input, stopped)) }])
}

/// read_image where it can't run (super::unavailable).
pub fn unavailable(why: &str) -> Toolbox { super::unavailable(definition(), why.into()) }

/// read_image as a request declares it, the same wherever it runs (context.rs).
fn definition() -> Value {
    let description = format!("Look at an image file in your workspace (or by absolute path on a board or in /tmp if accessible): a PNG, JPEG or GIF of up to {} MB, \
        which comes back as an image you see. A relative path is relative to the workspace.", MOST as f64 / 1024.0 / 1024.0);
    let properties = obj! {"path" => obj! {"type" => "string", "description" => "The image file"}};
    obj! {"name" => "read_image", "description" => description, "input_schema" => obj! {"type" => "object", "properties" => properties, "required" => vec!["path"]}}
}

/// Recognize only these raster formats, even on an imported log's image preview.
fn media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") { Some("image/png") }
    else if bytes.starts_with(b"\xff\xd8\xff") { Some("image/jpeg") }
    else if bytes.starts_with(b"GIF8") { Some("image/gif") }
    else { None }
}

/// The same access and format checks for the original read, each request and the preview.
fn read(files: &Files, path: &str, stopped: Stopped) -> Result<(&'static str, Vec<u8>), String> {
    // Don't relax edit's rules, including for a relative symlink in the workspace. Check both the
    // spelling and the resolved path against /tmp, and let the sandbox enforce its own mounts.
    let file = inside(&files.dir, &files.also, path).or_else(|why| {
        if cfg!(unix) && Path::new(path).starts_with("/tmp") { inside(Path::new("/tmp"), &[], path) } else { Err(why) }
    })?;
    // Avoid buffering a huge temporary file or waiting for a pipe. Check the actual length too,
    // since the file may change between this check and the read.
    let check_size = |len: u64| {
        if len <= MOST as u64 { return Ok(()) }
        Err(format!("{path} is {:.1} MB, past the {:.2} MB an image may be; make it smaller first", len as f64 / 1024.0 / 1024.0, MOST as f64 / 1024.0 / 1024.0))
    };
    if let Ok(m) = file.metadata() {
        if !m.is_file() { return Err(format!("{path} isn't a regular file").into()) }
        check_size(m.len())?;
    }
    let bytes = files.read(&file, stopped).map_err(|e| format!("{path}: {e}"))?;
    let kind = media_type(&bytes).ok_or_else(|| format!("{path} isn't a PNG, JPEG or GIF; convert it to one first"))?;
    check_size(bytes.len() as u64)?;
    Ok((kind, bytes))
}

fn fingerprint(bytes: &[u8]) -> String { STANDARD.encode(digest(&SHA256, bytes).as_ref()) }

/// No payload in the result. The byte count is what the planner charges against image budgets.
fn read_image(files: &Files, input: &Value, stopped: Stopped) -> Outcome {
    let path = input["path"].as_str().ok_or("read_image needs a path")?;
    let (kind, bytes) = read(files, path, stopped)?;
    let source = obj! {"type" => "file", "path" => path, "mediaType" => kind, "sha256" => fingerprint(&bytes), "encodedBytes" => bytes.len().div_ceil(3) * 4};
    let image = obj! {"type" => "image", "source" => source};
    Ok(vec![obj! {"type" => "text", "text" => path}, image].into())
}

const UNAVAILABLE: &str = "[image unavailable]";

/// An MCP image without a file is part of the outgoing tool response only. Hand it straight to the
/// next inference, by message, result and part index (not model-chosen IDs). Never log it or keep it
/// in the request history. A retry of the same outbound request can still serialize its input.
pub type Outgoing = HashMap<(u64, usize, usize), Value>;

pub fn separate(message: u64, results: &mut [Value]) -> Outgoing {
    let mut outgoing = Outgoing::new();
    for (i, result) in results.iter_mut().enumerate() {
        let Some(parts) = result["content"].as_array_mut() else { continue };
        for (j, part) in parts.iter_mut().enumerate() {
            if part.kind() != "image" || !part["source"]["data"].is_string() { continue }
            let bytes = connectome::blocks::image_bytes(part);
            outgoing.insert((message, i, j), part.take());
            // In history only the placeholder remains. The first request makes room for the actual
            // payload separately; charging a full image forever would distort later calibration.
            *part = obj! {"type" => "image", "tokenEstimate" => connectome::blocks::density_tokens(UNAVAILABLE),
                "source" => obj! {"type" => "omitted", "encodedBytes" => bytes}};
        }
    }
    outgoing
}

/// The file permissions of the current step, not those of the session that originally read it.
#[derive(Default)]
pub struct Sources {
    files: Option<Files>,
    pub outgoing: Outgoing,
}

impl Sources {
    pub fn new(dir: Option<PathBuf>, also: Vec<PathBuf>, limit: Duration, sandbox: Option<Sandbox>) -> Self {
        let files = dir.map(|dir| Files { dir, also, limit, sandbox });
        Self { files, outgoing: Outgoing::new() }
    }

    pub fn original(&self, source: &Value) -> Option<(&'static str, Vec<u8>)> {
        if source.kind() != "file" { return None }
        let expected = source["sha256"].as_str()?;
        let (kind, bytes) = read(self.files.as_ref()?, source["path"].as_str()?, &|| false).ok()?;
        (fingerprint(&bytes) == expected).then_some((kind, bytes))
    }

    /// Resolve a block only as it's written to the wire. The log reader, planner and cached request
    /// locations never receive the bytes. Images already dropped by the planner stay dropped.
    pub fn wire(&self, b: &Block, mut value: Value) -> Value {
        if b.images.is_empty() { return value }
        let resolve = |part: &mut Value, j| {
            if part.kind() != "image" { return }
            let source = &part["source"];
            if let At::Disk(file, id, i, _) = &b.at && file == "messages" && source.kind() == "omitted"
                && let Some(outbound) = self.outgoing.get(&(*id, *i, j)) {
                *part = outbound.clone();
            } else if let Some((kind, bytes)) = self.original(source) {
                part["source"] = obj! {"type" => "base64", "mediaType" => kind, "data" => STANDARD.encode(&bytes)};
            } else {
                *part = obj! {"type" => "text", "text" => UNAVAILABLE};
            }
        };
        if value.kind() == "image" { resolve(&mut value, 0) }
        else if let Some(parts) = value["content"].as_array_mut() {
            for (j, part) in parts.iter_mut().enumerate() { resolve(part, j) }
        }
        value
    }
}

/// Strip inline image blocks from a record before it crosses a storage boundary (Claude Code,
/// gateway and older imports/exports). Leave file references and unrelated data such as signed
/// thinking blocks alone. True if anything was removed.
pub fn redact(value: &mut Value) -> bool {
    match value {
        Value::Object(_) if (value.kind() == "image" && (value["source"]["data"].is_string() || value["data"].is_string()))
            || (value["mimeType"].as_str().is_some_and(|v| v.starts_with("image/")) && value["blob"].is_string()) => {
            *value = obj! {"type" => "text", "text" => "[image not retained]"};
            true
        }
        Value::String(s) if s.starts_with("data:image/") => {
            *s = "[image not retained]".into();
            true
        }
        // Visit every element even after the first match.
        Value::Array(items) => items.iter_mut().fold(false, |any, item| redact(item) || any),
        Value::Object(fields) => fields.values_mut().fold(false, |any, item| redact(item) || any),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectome::blocks::shape;
    use serde_json::json;

    #[test]
    fn inline_output_is_for_the_next_request_only() {
        let result = json!({"type":"tool_result", "toolUseId":"u", "content":[
            {"type":"text","text":"picture"},
            {"type":"image","source":{"type":"base64", "mediaType":"image/png", "data":"iVBORw0KGgo="}}
        ]});
        let mut logged = [result.clone()];
        let outgoing = separate(7, &mut logged);
        assert!(!logged[0].to_string().contains("iVBOR"));
        let b = shape(&logged[0], Some(At::Disk("messages".into(), 7, 0, vec![])));
        assert_eq!(b.images, [12]);
        let first = Sources { files: None, outgoing };
        assert_eq!(first.wire(&b, logged[0].clone()), result);
        let later = Sources::default().wire(&b, logged[0].clone());
        assert_eq!(later["content"][1]["text"], "[image unavailable]");
        assert_eq!(later["content"][0]["text"], "picture");
    }

    #[test]
    fn legacy_payloads_are_stripped_but_not_references_or_signatures() {
        let mut blocks = json!([{"type":"image","source":{"type":"file","path":"a.png","sha256":"hash"}},
            {"type":"image","source":{"data":"old-png"}}, {"type":"redacted_thinking","data":"signed"},
            {"type":"input_image","image_url":"data:image/jpeg;base64,old-jpg"}]);
        assert!(redact(&mut blocks));
        assert_eq!(blocks[0]["source"]["sha256"], "hash");
        assert_eq!(blocks[2]["data"], "signed");
        assert!(!blocks.to_string().contains("old-"));
        assert!(!redact(&mut blocks));
    }
}
