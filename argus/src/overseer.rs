//! The Warden: a second, weaker model running in parallel that reviews the main
//! agent's transcript and injects corrections. It never does the task itself.
//! By default it reuses the main model's llama-server (config `reuseModel`) —
//! reviews then cost a few seconds on the same GPU between turns and no second
//! process is spawned. A standalone warden server must live on a device the
//! main model does not use (two Vulkan processes on the 780M iGPU wedge it).
use crate::config::{ModelConfig, OverseerConfig};
use crate::llama::chat_simple_timeout;
use crate::agent::fmt_todos;
use serde_json::{json, Value};

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        format!("{}...[{}]", &s[..n], s.len() - n)
    }
}

/// Build a compact transcript view of the last messages for the warden.
fn transcript_view(messages: &[Value]) -> String {
    let tail: Vec<&Value> = messages.iter().rev().take(14).collect();
    let mut parts: Vec<String> = Vec::new();
    for m in tail.iter().rev() {
        let role = m["role"].as_str().unwrap_or("?");
        let mut c = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
            if !rc.is_empty() {
                c = format!("[thoughts {}] {}", rc.len(), c);
            }
        }
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            let calls: Vec<String> = tcs
                .iter()
                .map(|t| {
                    format!(
                        "{}({})",
                        t["function"]["name"].as_str().unwrap_or(""),
                        trunc(t["function"]["arguments"].as_str().unwrap_or(""), 200)
                    )
                })
                .collect();
            c = format!("{c} [calls: {}]", calls.join(", "));
        }
        parts.push(format!("{role}: {}", trunc(&c, 900)));
    }
    parts.join("\n")
}

/// Ask the warden to review the transcript. Returns Some(correction) if it flagged something.
/// `model` is the resolved warden server (reused main server or external url).
/// `todos` is the agent's current todo list, `subagent_log` its spawn_subagent activity —
/// both shown so the warden can flag a stale list or bad delegation.
pub fn review(ov: &OverseerConfig, model: &ModelConfig, messages: &[Value], todos: &[Value], subagent_log: &[String]) -> Result<Option<String>, String> {
    let sub_view = if subagent_log.is_empty() {
        "(no subagents spawned)".to_string()
    } else {
        subagent_log.iter().map(|l| format!("- {l}")).collect::<Vec<_>>().join("\n")
    };
    let mut body = json!({
        "model": "local",
        "messages": [
            {"role": "system", "content": ov.prompt},
            {"role": "user", "content": format!(
                "Here is the agent's recent transcript (oldest first):\n\n{}\n\nCurrent todo list:\n{}\n\nSubagent (spawn_subagent) activity:\n{}\n\nReply OK or CORRECTION: ...",
                transcript_view(messages),
                fmt_todos(todos),
                sub_view
            )},
        ],
        "max_tokens": ov.max_review_tokens,
        "stream": false,
    });
    if let (Some(b), Some(s)) = (body.as_object_mut(), ov.sampling_for(model).to_body().as_object().cloned()) {
        for (k, v) in s {
            b.insert(k, v);
        }
    }
    let resp = chat_simple_timeout(model, &body, ov.review_timeout_sec)?;
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if content.is_empty() || content.eq_ignore_ascii_case("OK") || content.starts_with("OK") && content.len() <= 8 {
        return Ok(None);
    }
    let note = content
        .strip_prefix("CORRECTION:")
        .unwrap_or(&content)
        .trim()
        .to_string();
    Ok(Some(trunc(&note, 600)))
}

/// Verdict of a pre-execution command review.
#[derive(Debug, Clone, PartialEq)]
pub enum Preflight {
    Ok,
    Warn(String),
    Block(String),
}

/// Review a shell command BEFORE the agent runs it. Cheap (small max_tokens, low
/// temperature via the warden sampling); on transport errors the caller should
/// fail open and run the command anyway.
pub fn preflight(ov: &OverseerConfig, model: &ModelConfig, command: &str, cwd: &str) -> Result<Preflight, String> {
    let mut body = json!({
        "model": "local",
        "messages": [
            {"role": "system", "content": ov.command_prompt},
            {"role": "user", "content": format!(
                "cwd: {cwd}\ncommand: {command}\n\nReply OK, WARN: <reason>, or BLOCK: <reason>."
            )},
        ],
        "max_tokens": ov.preflight_max_tokens,
        "stream": false,
    });
    if let (Some(b), Some(s)) = (body.as_object_mut(), ov.sampling_for(model).to_body().as_object().cloned()) {
        for (k, v) in s {
            b.insert(k, v);
        }
    }
    // preflight should be decisive, not creative
    if let Some(b) = body.as_object_mut() {
        b.insert("temperature".into(), json!(0.1));
    }
    let resp = chat_simple_timeout(model, &body, ov.review_timeout_sec.min(60))?;
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if content.is_empty() {
        return Ok(Preflight::Ok);
    }
    if let Some(rest) = content.strip_prefix("BLOCK") {
        return Ok(Preflight::Block(rest.trim_start_matches(':').trim().to_string()));
    }
    if let Some(rest) = content.strip_prefix("WARN") {
        return Ok(Preflight::Warn(rest.trim_start_matches(':').trim().to_string()));
    }
    Ok(Preflight::Ok)
}
