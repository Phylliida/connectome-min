//! The page's Record button: the page streams the microphone to Speechmatics' real-time API itself,
//! on a key that lasts a minute, which this asks Speechmatics for with the API key in settings.json
//! (Transcription), so the API key never reaches the page. A session started on the short key goes on
//! past its minute.

use crate::App;
use connectome::{json::Value, obj};

/// The seconds a key lasts: Speechmatics' least, enough for the page to open its connection.
const KEY_LIFE: u32 = 60;

/// What the page opens: Speechmatics' URL with a key that lasts a minute, and the transcription_config
/// to ask for.
pub fn open(app: &App) -> Result<Value, String> {
    let t = app.settings()?.transcription;
    if t.key.is_empty() {
        return Err("add a Speechmatics API key in Settings (Transcription) to record".into());
    }
    let sent = app.agent.post(&t.keys).header("authorization", &format!("Bearer {}", t.key)).header("content-type", "application/json").send(format!("{{\"ttl\":{KEY_LIFE}}}").as_bytes());
    let response = sent.map_err(|e| format!("{}: {e}", t.keys))?;
    let status = response.status().as_u16();
    let text = response.into_body().read_to_string().map_err(|e| format!("{}: {e}", t.keys))?;
    if !(200..300).contains(&status) {
        return Err(format!("Speechmatics gave no key (HTTP {status}): {}", text.chars().take(300).collect::<String>()));
    }
    let answer: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", t.keys))?;
    let key = answer["key_value"].as_str().ok_or(format!("{}: no key_value in its answer", t.keys))?;
    Ok(obj! {"url" => format!("{}?jwt={key}", t.url), "config" => t.config})
}
