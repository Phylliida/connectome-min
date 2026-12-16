//! The read_image tool: an image in the workspace, a board or /tmp, for sessions whose model takes
//! images (their `images` setting). Only absolute paths can opt into /tmp. As with edit, a command
//! in bash's sandbox reads the file; no new directories are bound for this tool. It takes what both the Messages API and llama.cpp's
//! server take, PNG, JPEG and GIF (not WebP, which llama.cpp can't read) of up to MOST bytes: an image
//! a provider refuses would fail every request after it. A call asks first.

use super::{edit::{inside, Files}, Outcome, Stopped, Tool, Toolbox};
use crate::settings::Sandbox;
use base64::{engine::general_purpose::STANDARD, Engine};
use connectome::{json::Value, obj};
use std::{path::{Path, PathBuf}, time::Duration};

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
pub fn media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") { Some("image/png") }
    else if bytes.starts_with(b"\xff\xd8\xff") { Some("image/jpeg") }
    else if bytes.starts_with(b"GIF8") { Some("image/gif") }
    else { None }
}

/// The file's name and the image, as the library logs a tool result's blocks.
fn read_image(files: &Files, input: &Value, stopped: Stopped) -> Outcome {
    let path = input["path"].as_str().ok_or("read_image needs a path")?;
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
    let image = obj! {"type" => "image", "source" => obj! {"type" => "base64", "mediaType" => kind, "data" => STANDARD.encode(&bytes)}};
    Ok(vec![obj! {"type" => "text", "text" => path}, image].into())
}
