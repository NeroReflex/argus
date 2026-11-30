//! llama-server access + HTTP via reqwest (blocking, rustls) with SSE streaming.
//!
//! argus has NO embedded llama.cpp backend and never spawns a process: every model
//! profile points at an already-running llama-server via `url`. argus only
//! health-checks it and talks HTTP.
use crate::config::ModelConfig;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct LlamaManager {
    /// per-key locks so concurrent ensure_running calls for the same key don't
    /// health-check in a racy way
    locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    log_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub enum Hook {
    Text(String),
    Thought(String),
    /// The model's final answer, delivered via the `final_answer` tool. Mapped to a
    /// custom `_final_answer` session update so clients can render it prominently.
    FinalAnswer(String),
    /// The current todo list, emitted after every `todo` tool call as a custom
    /// `_todos` session update so clients can render a live todo widget.
    Todos(Vec<serde_json::Value>),
    ToolCall { id: String, title: String, kind: String, status: String, detail: Option<String> },
    Notice(String),
}

fn client(timeout: Duration) -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
        .expect("reqwest client")
}

pub fn http_get(url: &str, max_secs: u64) -> Option<String> {
    let c = client(Duration::from_secs(max_secs));
    let r = c.get(url).send().ok()?;
    if r.status().is_success() {
        Some(r.text().ok()?)
    } else {
        None
    }
}

impl LlamaManager {
    pub fn new(log_dir: PathBuf) -> Self {
        std::fs::create_dir_all(&log_dir).ok();
        LlamaManager {
            locks: Mutex::new(HashMap::new()),
            log_dir,
        }
    }

    pub fn is_healthy(&self, model: &ModelConfig) -> bool {
        http_get(&format!("{}/health", model.base_url()), 3)
            .map(|b| b.contains("\"status\":\"ok\"") || b.contains("\"status\": \"ok\""))
            .unwrap_or(false)
    }

    pub fn ensure_running(&self, key: &str, model: &ModelConfig) -> Result<(), String> {
        self.ensure_running_with_timeout(key, model, 15 * 60)
    }

    /// Make sure the profile's live server answers /health. argus never starts or
    /// stops servers — it only waits (bounded) for the external server to come up.
    /// Returns Err (instead of panicking) when the deadline passes, so an
    /// unreachable model never freezes the caller.
    pub fn ensure_running_with_timeout(&self, key: &str, model: &ModelConfig, timeout_secs: u64) -> Result<(), String> {
        let lock = {
            let mut locks = self.locks.lock().unwrap();
            locks.entry(key.to_string()).or_default().clone()
        };
        let _guard = lock.lock().unwrap();
        if self.is_healthy(model) {
            return Ok(());
        }
        eprintln!("[argus] waiting for server for {key} at {} (max {timeout_secs}s)...", model.base_url());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
        while std::time::Instant::now() < deadline {
            if self.is_healthy(model) {
                eprintln!("[argus] server for {key} healthy");
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
        Err(format!("server for {key} at {} not healthy within {timeout_secs}s", model.base_url()))
    }
}

/// One streaming chat completion against a llama-server. Calls `hook` for each event.
/// Returns (message, usage).
pub fn chat_stream(
    model: &ModelConfig,
    body: &Value,
    hook: &mut dyn FnMut(Hook),
) -> Result<(Value, Value), String> {
    let url = format!("{}/v1/chat/completions", model.base_url());
    if std::env::var("ARGUS_DEBUG").is_ok() {
        eprintln!("[argus-debug] body: {}", serde_json::to_string(body).unwrap_or_default());
    }
    let c = client(Duration::from_secs(3600));
    let mut resp = c
        .post(&url)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(body).map_err(|e| e.to_string())?)
        .send()
        .map_err(|e| format!("POST {url}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let txt = resp.text().unwrap_or_default();
        return Err(format!("http {status}: {}", &txt[..txt.len().min(500)]));
    }
    let mut message = json!({"role":"assistant","content":"","reasoning_content":"","tool_calls":[]});
    let mut usage = json!({"prompt_tokens":0,"completion_tokens":0});
    // SSE: blocking Response implements Read; read chunks, split into lines, handle "data: {...}"
    let mut pending = String::new();
    let mut raw = [0u8; 16384];
    loop {
        let n = resp.read(&mut raw).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        pending.push_str(&String::from_utf8_lossy(&raw[..n]));
        while let Some(nl) = pending.find('\n') {
            let line = pending[..nl].trim().to_string();
            pending.drain(..nl + 1);
            let t = line.as_str();
            if !t.starts_with("data:") {
                continue;
            }
            let data = t[5..].trim();
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if let Some(u) = chunk.get("usage") {
            usage = u.clone();
        }
        let delta = &chunk["choices"][0]["delta"];
        if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
            if let Some(m) = message.as_object_mut() {
                let cur = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                m.insert("content".into(), Value::String(format!("{cur}{c}")));
            }
            hook(Hook::Text(c.to_string()));
        }
        if let Some(r) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
            if let Some(m) = message.as_object_mut() {
                let cur = m.get("reasoning_content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                m.insert("reasoning_content".into(), Value::String(format!("{cur}{r}")));
            }
            hook(Hook::Thought(r.to_string()));
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
            let mut arr = message["tool_calls"].as_array().cloned().unwrap_or_default();
            for tc in tcs {
                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                while arr.len() <= idx {
                    arr.push(json!({"id":null,"type":"function","function":{"name":"","arguments":""}}));
                }
                let mut e = arr[idx].clone();
                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                    e["id"] = Value::String(id.to_string());
                }
                if let Some(n) = tc["function"]["name"].as_str() {
                    let cur = e["function"]["name"].as_str().unwrap_or("").to_string();
                    e["function"]["name"] = Value::String(format!("{cur}{n}"));
                }
                if let Some(a) = tc["function"]["arguments"].as_str() {
                    let cur = e["function"]["arguments"].as_str().unwrap_or("").to_string();
                    e["function"]["arguments"] = Value::String(format!("{cur}{a}"));
                }
                arr[idx] = e;
            }
            if let Some(m) = message.as_object_mut() {
                m.insert("tool_calls".into(), Value::Array(arr));
            }
            }
        }
    }
    Ok((message, usage))
}

/// Non-streaming chat completion (used by the overseer).
pub fn chat_simple(model: &ModelConfig, body: &Value) -> Result<Value, String> {
    chat_simple_timeout(model, body, 600)
}

/// Non-streaming chat completion with an explicit timeout (seconds).
pub fn chat_simple_timeout(model: &ModelConfig, body: &Value, timeout_secs: u64) -> Result<Value, String> {
    let url = format!("{}/v1/chat/completions", model.base_url());
    let c = client(Duration::from_secs(timeout_secs));
    let resp = c
        .post(&url)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(body).map_err(|e| e.to_string())?)
        .send()
        .map_err(|e| format!("POST {url}: {e}"))?;
    let status = resp.status();
    let txt = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("http {status}: {}", &txt[..txt.len().min(500)]));
    }
    serde_json::from_str(&txt).map_err(|e| e.to_string())
}

/// Drain a child's stdout/stderr into a file (helper for the bridge mode).
pub fn drain_to_file(mut r: impl Read, mut f: impl Write) {
    let mut b = [0u8; 65536];
    loop {
        match r.read(&mut b) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if f.write_all(&b[..n]).is_err() {
                    break;
                }
            }
        }
    }
}
