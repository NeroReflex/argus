//! argus — local LLM ACP agent server in Rust (ACP protocol v2, NDJSON over stdio).
//!
//! Modes:
//!   argus                 ACP v2 (NDJSON over stdio)
//!   argus --bridge PORT   expose ACP over TCP: each connection gets a fresh server
//!   argus --chat "prompt" debug one streaming chat against the default model
//!
//! argus has NO embedded llama.cpp backend and NEVER spawns a llama-server
//! process: every model profile points at a live server via `url` (HTTP only).
//!
//! Config: env ACP_LLM_CONFIG, else config.json next to the binary, else ./config.json
mod agent;
mod config;
mod llama;
mod overseer;

use agent::{hook_update, send_update, AgentHooks, SubagentCtx};
use config::{load_config, AcpConfig, ModelConfig};
use llama::{Hook, LlamaManager};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct Session {
    cwd: String,
    model_key: String,
    abort: Arc<AtomicBool>,
    /// stored conversation history, used to seed the next prompt on a resumed session
    history: Vec<Value>,
}

struct State {
    cfg: AcpConfig,
    manager: Arc<LlamaManager>,
    sessions: Mutex<HashMap<String, Session>>,
    /// monotonic id source for ACP message ids
    ids: AtomicU64,
    /// in-flight agent->client requests (elicitation/create), request id -> response channel
    pending_requests: Mutex<HashMap<String, std::sync::mpsc::Sender<Value>>>,
    /// prompt request id -> session id, for $/cancel_request
    prompt_requests: Mutex<HashMap<String, String>>,
}

impl State {
    fn next_id(&self) -> u64 {
        self.ids.fetch_add(1, Ordering::Relaxed) + 1
    }
}

// ---------------------------------------------------------------------------
// Session persistence (ACP v2 session/list, session/resume, session/delete).
// SQLite at <config dir>/sessions.db; the whole conversation lives in one row
// (messages as a JSON array), so a session loads with a single query.
// ---------------------------------------------------------------------------

use rusqlite::Connection;
use std::sync::OnceLock;

fn db() -> &'static Mutex<Connection> {
    static DB: OnceLock<Mutex<Connection>> = OnceLock::new();
    DB.get_or_init(|| Mutex::new({
        let dir = config::config_path().parent().map(|p| p.to_path_buf()).unwrap_or_else(|| std::path::PathBuf::from("."));
        let _ = std::fs::create_dir_all(&dir);
        let conn = Connection::open(dir.join("sessions.db")).expect("open sessions.db");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                cwd TEXT NOT NULL,
                title TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                messages TEXT NOT NULL DEFAULT '[]'
            )",
            [],
        )
        .expect("create sessions table");
        conn
    }))
}

fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = secs / 86400;
    let rem = secs % 86400;
    let (h, m, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z: i64 = days as i64 + 719468;
    let era: i64 = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", yr, mo, d, h, m, sec)
}

fn save_session(session_id: &str, cwd: &str, title: Option<&str>, messages: &[Value]) {
    let now = now_rfc3339();
    let msgs = serde_json::to_string(messages).unwrap_or_else(|_| "[]".into());
    db().lock().unwrap().execute(
        "INSERT INTO sessions (session_id, cwd, title, created_at, updated_at, messages)
         VALUES (?1, ?2, ?3, COALESCE((SELECT created_at FROM sessions WHERE session_id = ?1), ?4), ?4, ?5)
         ON CONFLICT(session_id) DO UPDATE SET cwd = ?2, title = COALESCE(?3, title), updated_at = ?4, messages = ?5",
        rusqlite::params![session_id, cwd, title, now, msgs],
    )
    .ok();
}

/// Load a whole conversation with ONE query.
fn load_session(session_id: &str) -> Option<Value> {
    let conn = db().lock().unwrap();
    let res = conn.query_row(
        "SELECT cwd, title, updated_at, messages FROM sessions WHERE session_id = ?1",
        rusqlite::params![session_id],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        },
    );
    let (cwd, title, updated, msgs) = match res {
        Ok(v) => v,
        Err(_) => return None,
    };
    let messages: Vec<Value> = serde_json::from_str(&msgs).unwrap_or_default();
    Some(json!({
        "sessionId": session_id,
        "cwd": cwd,
        "title": title,
        "updatedAt": updated,
        "messages": messages,
    }))
}

fn list_session_files(cwd_filter: Option<&str>) -> Vec<Value> {
    let conn = db().lock().unwrap();
    let sql = match cwd_filter {
        Some(_) => "SELECT session_id, cwd, title, updated_at FROM sessions WHERE cwd = ?1 ORDER BY updated_at DESC",
        None => "SELECT session_id, cwd, title, updated_at FROM sessions ORDER BY updated_at DESC",
    };
    let mut stmt = match conn.prepare(sql) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let map = |r: &rusqlite::Row| -> rusqlite::Result<Value> {
        Ok(json!({
            "sessionId": r.get::<_, String>(0)?,
            "cwd": r.get::<_, String>(1)?,
            "title": r.get::<_, Option<String>>(2)?,
            "updatedAt": r.get::<_, String>(3)?,
        }))
    };
    let rows = match cwd_filter {
        Some(c) => stmt.query_map(rusqlite::params![c], map),
        None => stmt.query_map([], map),
    };
    match rows {
        Ok(rs) => rs.flatten().collect(),
        Err(_) => Vec::new(),
    }
}

fn delete_session_file(session_id: &str) {
    db().lock().unwrap().execute("DELETE FROM sessions WHERE session_id = ?1", rusqlite::params![session_id]).ok();
}

fn model_config_option(cfg: &AcpConfig, current: &str) -> Value {
    json!({
        "configId": "model",
        "name": "Model",
        "description": "Which local model profile to use (each profile is a live llama-server `url`)",
        "type": "select",
        "currentValue": current,
        "options": cfg.models.iter().map(|(k, m)| json!({"value": k, "name": m.label})).collect::<Vec<_>>(),
    })
}

fn send(out: &Arc<Mutex<dyn Write + Send + 'static>>, msg: Value) {
    let mut o = out.lock().unwrap();
    let _ = writeln!(o, "{}", msg);
    let _ = o.flush();
}

fn handle_request(state: &Arc<State>, out: &Arc<Mutex<dyn Write + Send + 'static>>, id: Value, method: &str, params: &Value) -> Value {
    match method {
        // ---- ACP v2 initialize: {protocolVersion, info, capabilities?} ----
        "initialize" => json!({
            "protocolVersion": 2,
            "info": {"name": "argus", "title": "Argus local LLM ACP agent (Rust, talks to a live llama-server over HTTP)", "version": "0.2.0"},
            "capabilities": {
                "session": {
                    "prompt": {"image": false, "audio": false, "embeddedContext": false},
                    "mcp": {"http": false, "sse": false},
                    "options": {},
                    "delete": {},
                }
            },
            "authMethods": [],
        }),
        // ---- ACP v2 session/new: request {cwd, mcpServers?, ...} -> {sessionId, configOptions?} ----
        "session/new" => {
            let cwd = params.get("cwd").and_then(|v| v.as_str()).unwrap_or(".").to_string();
            let session_id = format!("{:032x}", rand_id());
            let model_key = state.cfg.default_model.clone();
            state.sessions.lock().unwrap().insert(session_id.clone(), Session {
                cwd: cwd.clone(),
                model_key: model_key.clone(),
                abort: Arc::new(AtomicBool::new(false)),
                history: Vec::new(),
            });
            save_session(&session_id, &cwd, None, &[]);
            // start the LLM server right away so the first prompt is fast
            if let Some(m) = state.cfg.models.get(&model_key) {
                let (k, m2) = (model_key.clone(), m.clone());
                let mgr = state.manager.clone();
                std::thread::spawn(move || {
                    if let Err(e) = mgr.ensure_running(&k, &m2) {
                        eprintln!("[argus] model server for {k} failed to start: {e}");
                    }
                });
            }
            json!({
                "sessionId": session_id,
                "configOptions": [model_config_option(&state.cfg, &model_key)],
            })
        }
        // ---- ACP v2 session/set_config_option: {sessionId, configId, value} -> {configOptions} ----
        "session/set_config_option" => {
            let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let mut sess = state.sessions.lock().unwrap();
            let session = match sess.get_mut(&sid) {
                Some(s) => s,
                None => return json!({"__error__": "unknown session"}),
            };
            if params.get("configId").and_then(|v| v.as_str()) == Some("model") {
                if let Some(v) = params.get("value").and_then(|v| v.as_str()) {
                    if state.cfg.models.contains_key(v) {
                        session.model_key = v.to_string();
                        let (k, m2) = (v.to_string(), state.cfg.models[v].clone());
                        let mgr = state.manager.clone();
                        std::thread::spawn(move || {
                            if let Err(e) = mgr.ensure_running(&k, &m2) {
                                eprintln!("[argus] model server for {k} failed to start: {e}");
                            }
                        });
                    }
                }
            }
            json!({"configOptions": [model_config_option(&state.cfg, &session.model_key)]})
        }
        // ---- ACP v2 session/prompt: responds {messageId} once the user message is
        //      inserted; the run streams session/update notifications and ends with a
        //      state_update (idle, stopReason) ----
        "session/prompt" => {
            let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
            state.prompt_requests.lock().unwrap().insert(id.to_string(), sid.clone());
            let (cwd, model_key, abort, history) = {
                let sess = state.sessions.lock().unwrap();
                match sess.get(&sid) {
                    Some(s) => (s.cwd.clone(), s.model_key.clone(), s.abort.clone(), s.history.clone()),
                    None => return json!({"__error__": "unknown session"}),
                }
            };
            let model: ModelConfig = match state.cfg.models.get(&model_key) {
                Some(m) => m.clone(),
                None => return json!({"__error__": format!("model {model_key} not in config")}),
            };
            let user_text = params.get("prompt").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|b| {
                        if b.get("type").and_then(|v| v.as_str()) == Some("text") {
                            b.get("text").and_then(|v| v.as_str())
                        } else if b.get("type").and_then(|v| v.as_str()) == Some("resource_link") {
                            b.get("uri").and_then(|v| v.as_str())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            }).unwrap_or_default();
            let message_id = format!("m{}", state.next_id());
            // echo the inserted user message (v2: agents MUST echo it during the session)
            send_update(out, &sid, json!({
                "sessionUpdate": "user_message",
                "messageId": message_id,
                "content": {"type": "text", "text": user_text},
            }));
            // abort any previous prompt on this session
            {
                let sess = state.sessions.lock().unwrap();
                if let Some(s) = sess.get(&sid) {
                    s.abort.store(true, Ordering::Relaxed);
                }
            }
            abort.store(false, Ordering::Relaxed);
            send_update(out, &sid, json!({"sessionUpdate":"state_update","state":"running"}));
            // run the agent in a thread; completion is reported via state_update
            let st = state.clone();
            let out2 = out.clone();
            let sid2 = sid.clone();
            let id_str = id.to_string();
            let spawned = Arc::new(Mutex::new(0u32));
            std::thread::spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Err(e) = st.manager.ensure_running(&model_key, &model) {
                        return Err(format!("model server for {model_key} failed to start: {e}"));
                    }
                    let sub = SubagentCtx {
                        out: out2.clone(),
                        session_id: sid2.clone(),
                        depth: 0,
                        spawned: spawned.clone(),
                    };
                    let ids = Arc::new(AtomicU64::new(0));
                    let out3 = out2.clone();
                    let sid3 = sid2.clone();
                    let ids2 = ids.clone();
                    let mut cb = move |ev: Hook| {
                        let mut n = ids2.load(Ordering::Relaxed);
                        let u = hook_update(ev, &mut n);
                        ids2.store(n, Ordering::Relaxed);
                        send_update(&out3, &sid3, u);
                    };
                    let mut hooks = AgentHooks { on_event: &mut cb };
                    let t0 = std::time::Instant::now();
                    let r = agent::run_agent(&cwd, &model, &st.cfg, &st.manager, &user_text, &mut hooks, &abort, Some(&sub), history.clone());
                    // per-message stats for the client: wall clock + token throughput
                    let elapsed_ms = t0.elapsed().as_millis() as u64;
                    let tps = if elapsed_ms > 0 { (r.completion_tokens as f64) * 1000.0 / (elapsed_ms as f64) } else { 0.0 };
                    send_update(&out2, &sid2, json!({
                        "sessionUpdate": "_usage",
                        "prompt_tokens": r.prompt_tokens,
                        "completion_tokens": r.completion_tokens,
                        "elapsed_ms": elapsed_ms,
                        "tok_per_s": (tps * 10.0).round() / 10.0,
                        "turns": r.turns,
                    }));
                    Ok(r)
                }));
                let (result, err) = match res {
                    Ok(Ok(r)) => (Some(r), None),
                    Ok(Err(e)) => (None, Some(e)),
                    Err(e) => {
                        // downcast the panic payload to its actual message instead of "Any { .. }"
                        let msg = if let Some(s) = e.downcast_ref::<&str>() {
                            s.to_string()
                        } else if let Some(s) = e.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic".to_string()
                        };
                        (None, Some(format!("panic: {msg}")))
                    }
                };
                st.prompt_requests.lock().unwrap().remove(&id_str);
                match (result, err) {
                    (Some(r), _) => {
                        eprintln!("[argus] prompt done: turns={} tok={}/{} stop={}", r.turns, r.prompt_tokens, r.completion_tokens, r.stop_reason);
                        // persist the transcript for session/list + session/resume
                        // name the session with the LLM from the first USER message
                        // (messages[0] is the system prompt — must not be used here).
                        // Done synchronously before the idle update so the client's
                        // session/list refresh (triggered by that update) sees the title.
                        let first_user = r.messages.iter()
                            .find(|m| m["role"].as_str() == Some("user"))
                            .and_then(|m| m["content"].as_str())
                            .map(|c| trunc_str(c, 200))
                            .unwrap_or_default();
                        let already_titled = load_session(&sid2)
                            .and_then(|v| v["title"].as_str().map(|t| !t.is_empty()))
                            .unwrap_or(false);
                        let mut title: Option<String> = None;
                        if !already_titled && !first_user.is_empty() {
                            let body = json!({
                                "model": "local",
                                "messages": [
                                    {"role":"system","content":"You name chat sessions. Given the user's first message, reply with ONLY a short title (max 6 words, no quotes, no punctuation at the end)."},
                                    {"role":"user","content": first_user},
                                ],
                                "max_tokens": 24,
                                "stream": false,
                                "temperature": 0.3,
                                "chat_template_kwargs": {"enable_thinking": false},
                            });
                            if let Ok(resp) = llama::chat_simple_timeout(&model, &body, 30) {
                                let t = resp["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().trim_matches('"').to_string();
                                if !t.is_empty() {
                                    title = Some(trunc_str(&t, 60));
                                }
                            }
                        }
                        save_session(&sid2, &cwd, title.as_deref(), &r.messages);
                        // remember history so a later prompt in this session continues the conversation
                        if let Some(s) = st.sessions.lock().unwrap().get_mut(&sid2) {
                            s.history = r.messages.clone();
                        }
                        send_update(&out2, &sid2, json!({"sessionUpdate":"state_update","state":"idle","stopReason": r.stop_reason, "background": []}));
                    }
                    (None, Some(e)) => {
                        eprintln!("[argus] prompt failed: {e}");
                        send_update(&out2, &sid2, json!({"sessionUpdate":"notice","severity":"error","title":trunc_str(&e, 4000)}));
                        send_update(&out2, &sid2, json!({"sessionUpdate":"_usage","prompt_tokens":0,"completion_tokens":0,"elapsed_ms":0,"tok_per_s":0.0,"turns":0}));
                        send_update(&out2, &sid2, json!({"sessionUpdate":"state_update","state":"idle","stopReason":"error","error":{"code":-32000,"message":trunc_str(&e, 4000)}, "background": []}));
                    }
                    _ => {}
                }
            });
            // v2: the prompt response carries the inserted user message's id
            json!({"messageId": message_id})
        }
        "session/close" => {
            let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
            state.sessions.lock().unwrap().remove(sid);
            json!({})
        }
        // ---- ACP v2 session/list: {cwd?, cursor?} -> {sessions: SessionInfo[], nextCursor?} ----
        "session/list" => {
            let cwd = params.get("cwd").and_then(|v| v.as_str());
            let sessions: Vec<Value> = list_session_files(cwd)
                .iter()
                .map(|v| json!({
                    "sessionId": v["sessionId"],
                    "cwd": v["cwd"],
                    "title": v["title"],
                    "updatedAt": v["updatedAt"],
                }))
                .collect();
            json!({"sessions": sessions, "nextCursor": Value::Null})
        }
        // ---- ACP v2 session/resume: {sessionId, cwd} -> replay history, then idle state_update ----
        "session/resume" => {
            let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let cwd = params.get("cwd").and_then(|v| v.as_str()).unwrap_or(".").to_string();
            let Some(doc) = load_session(&sid) else {
                return json!({"__error__": format!("unknown session {sid}")});
            };
            let model_key = state.cfg.default_model.clone();
            let history: Vec<Value> = doc["messages"].as_array().cloned().unwrap_or_default();
            state.sessions.lock().unwrap().insert(sid.clone(), Session {
                cwd: cwd.clone(),
                model_key: model_key.clone(),
                abort: Arc::new(AtomicBool::new(false)),
                history: history.clone(),
            });
            // replay the transcript to the client as message upserts.
            // The stored history is the raw chat-completion message list: assistant
            // messages that only made tool calls have content=null (they would replay
            // as empty ghost bubbles) and tool results have role="tool" — reconstruct
            // both properly instead of dumping raw roles.
            fn content_text(m: &Value) -> String {
                match &m["content"] {
                    Value::String(s) => s.clone(),
                    Value::Array(parts) => parts.iter()
                        .filter(|p| p["type"].as_str() == Some("text"))
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                }
            }
            // tool_call id -> tool name, from assistant messages, so tool results can be labeled
            let mut tool_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
            for m in &history {
                if m["role"].as_str() == Some("assistant") {
                    if let Some(tcs) = m["tool_calls"].as_array() {
                        for tc in tcs {
                            let id = tc["id"].as_str().unwrap_or("").to_string();
                            let name = tc["function"]["name"].as_str().unwrap_or("tool").to_string();
                            if !id.is_empty() { tool_names.insert(id, name); }
                        }
                    }
                }
            }
            let mut n = 0u64;
            for m in &history {
                n += 1;
                let role = m["role"].as_str().unwrap_or("");
                let mid = format!("r{n}");
                match role {
                    "user" => {
                        let text = content_text(m);
                        // skip internal nudges, not real user turns
                        if text.is_empty() || text.starts_with("(system note:") { continue; }
                        let out_r = out.clone();
                        send_update(&out_r, &sid, json!({"sessionUpdate":"user_message","messageId":mid,"content":[{"type":"text","text":text}]}));
                    }
                    "assistant" => {
                        // replay the thinking block first, if the model produced one
                        if let Some(rc) = m["reasoning_content"].as_str() {
                            if !rc.trim().is_empty() {
                                let out_r = out.clone();
                                send_update(&out_r, &sid, json!({"sessionUpdate":"agent_thought","messageId":mid,"content":[{"type":"text","text":rc}]}));
                            }
                        }
                        let text = content_text(m);
                        if !text.is_empty() {
                            let out_r = out.clone();
                            send_update(&out_r, &sid, json!({"sessionUpdate":"agent_message","messageId":mid,"content":[{"type":"text","text":text}]}));
                        }
                        // replay each tool call the assistant made
                        if let Some(tcs) = m["tool_calls"].as_array() {
                            for tc in tcs {
                                let id = tc["id"].as_str().unwrap_or("").to_string();
                                let name = tc["function"]["name"].as_str().unwrap_or("tool").to_string();
                                let args = tc["function"]["arguments"].as_str().unwrap_or("{}").to_string();
                                let kind = if name == "bash" { "execute" } else if name == "read_file" || name == "list_dir" || name == "grep" { "read" } else { "edit" };
                                let out_r = out.clone();
                                send_update(&out_r, &sid, json!({
                                    "sessionUpdate": "tool_call_update",
                                    "toolCallId": id,
                                    "title": name,
                                    "kind": kind,
                                    "status": "completed",
                                    "content": [{"type": "text", "text": trunc_str(&args, 300)}],
                                }));
                            }
                        }
                    }
                    "tool" => {
                        // the tool result for the preceding assistant tool_call
                        let id = m["tool_call_id"].as_str().unwrap_or("").to_string();
                        if id.is_empty() { continue; }
                        let name = tool_names.get(&id).cloned().unwrap_or_else(|| "tool".into());
                        let text = content_text(m);
                        let out_r = out.clone();
                        send_update(&out_r, &sid, json!({
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": id,
                            "title": name,
                            "status": "completed",
                            "content": [{"type": "text", "text": trunc_str(&text, 500)}],
                        }));
                    }
                    _ => {}
                }
            }
            // v2: MUST send a current state_update after replay and before the response
            let out_r = out.clone();
            send_update(&out_r, &sid, json!({"sessionUpdate":"state_update","state":"idle","background":[]}));
            json!({
                "configOptions": [model_config_option(&state.cfg, &model_key)],
            })
        }
        // ---- ACP v2 session/delete: {sessionId} -> {} ----
        "session/delete" => {
            let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("").to_string();
            state.sessions.lock().unwrap().remove(&sid);
            delete_session_file(&sid);
            json!({})
        }
        "tool_call/cancel" => {
            let tcid = params.get("toolCallId").and_then(|v| v.as_str()).unwrap_or("").to_string();
            agent::cancel_tool_call(&tcid);
            json!({})
        }
        // defensive: we never send permission requests, but answer if a client does
        "session/request_permission" => {
            let opts = params.get("options").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let opt = opts.iter().find(|o| {
                o.get("name").and_then(|v| v.as_str()).map(|n| n.to_lowercase().contains("allow")).unwrap_or(false)
            }).cloned().or_else(|| opts.first().cloned());
            match opt {
                Some(o) => json!({"outcome": {"outcome": "selected", "optionId": o.get("optionId").cloned().unwrap_or(json!("allow"))}}),
                None => json!({"outcome": {"outcome": "cancelled"}}),
            }
        }
        _ => return Value::Null, // signal: method not implemented
    }
}

fn trunc_str(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        let mut end = n.min(s.len());
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &s[..end])
    }
}

fn rand_id() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let mut x = t ^ (std::process::id() as u128) << 64;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x
}

/// One NDJSON JSON-RPC connection (stdio or TCP).
// ---------------------------------------------------------------------------
// Agent-initiated requests (elicitation/create) with response routing
// ---------------------------------------------------------------------------

static PENDING_REQUESTS: OnceLock<Mutex<HashMap<String, std::sync::mpsc::Sender<Value>>>> = OnceLock::new();
static NEXT_REQ: AtomicU64 = AtomicU64::new(1);

fn pending_requests() -> &'static Mutex<HashMap<String, std::sync::mpsc::Sender<Value>>> {
    PENDING_REQUESTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Send an `elicitation/create` form request to the client and wait (bounded) for
/// the user's answer. Returns the response Value, or None on timeout/error.
pub fn elicit(
    out: &Arc<Mutex<dyn Write + Send + 'static>>,
    session_id: &str,
    message: &str,
    requested_schema: Value,
) -> Option<Value> {
    let id = NEXT_REQ.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = std::sync::mpsc::channel();
    pending_requests().lock().unwrap().insert(id.to_string(), tx);
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "elicitation/create",
        "params": {
            "message": message,
            "mode": {
                "form": {
                    "requestedSchema": requested_schema,
                    "sessionId": session_id,
                }
            }
        }
    });
    {
        let mut o = out.lock().unwrap();
        let _ = writeln!(o, "{}", req);
        let _ = o.flush();
    }
    match rx.recv_timeout(std::time::Duration::from_secs(180)) {
        Ok(resp) => {
            if let Some(err) = resp.get("error") {
                eprintln!("[argus] elicitation error: {err}");
                return None;
            }
            resp.get("result").cloned()
        }
        Err(_) => {
            pending_requests().lock().unwrap().remove(&id.to_string());
            None
        }
    }
}

fn serve_conn(state: Arc<State>, reader: impl BufRead, writer: impl Write + Send + 'static) {
    let out: Arc<Mutex<dyn Write + Send + 'static>> = Arc::new(Mutex::new(writer));
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let id = msg.get("id").cloned();
        let params = msg.get("params").cloned().unwrap_or(json!({}));
        if method.is_empty() {
            // a RESPONSE to an agent-initiated request (elicitation/create): route it
            if let Some(idv) = &id {
                let key = idv.to_string();
                let tx = pending_requests().lock().unwrap().remove(&key);
                if let Some(tx) = tx {
                    let _ = tx.send(msg.clone());
                }
            }
            continue;
        }
        if id.is_none() {
            // notification
            if method == "session/cancel" {
                let sid = params.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(s) = state.sessions.lock().unwrap().get(sid) {
                    s.abort.store(true, Ordering::Relaxed);
                }
            } else if method == "$/cancel_request" {
                // standard JSON-RPC cancellation: abort the session behind that request id
                let rid = params.get("requestId").cloned().map(|v| v.to_string()).unwrap_or_default();
                if let Some(sid) = state.prompt_requests.lock().unwrap().get(&rid).cloned() {
                    if let Some(s) = state.sessions.lock().unwrap().get(&sid) {
                        s.abort.store(true, Ordering::Relaxed);
                    }
                }
            }
            continue;
        }
        let id = id.unwrap();
        let result = handle_request(&state, &out, id.clone(), &method, &params);
        if result.is_null() {
            send(&out, json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":format!("method not implemented: {method})")}}));
        } else if let Some(err) = result.get("__error__").and_then(|v| v.as_str()) {
            send(&out, json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":err}}));
        } else {
            send(&out, json!({"jsonrpc":"2.0","id":id,"result":result}));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = load_config();
    let log_dir = std::env::var("ARGUS_LOG_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            config::config_path().parent().map(|p| p.join("logs")).unwrap_or_else(|| std::path::PathBuf::from("logs"))
        });
    let state = Arc::new(State {
        cfg,
        manager: Arc::new(LlamaManager::new(log_dir.clone())),
        sessions: Mutex::new(HashMap::new()),
        ids: AtomicU64::new(0),
        pending_requests: Mutex::new(HashMap::new()),
        prompt_requests: Mutex::new(HashMap::new()),
    });

    // --chat "prompt" : debug one streaming chat against the default model, print result
    if args.len() >= 3 && args[1] == "--chat" {
        let model = state.cfg.models.get(&state.cfg.default_model.clone()).unwrap().clone();
        if let Err(e) = state.manager.ensure_running("debug", &model) {
            println!("ERR={e}");
            return;
        }
        let body = json!({
            "model": "local",
            "messages": [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": args[2]},
            ],
            "tools": [],
            "tool_choice": "auto",
            "max_tokens": 256,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let mut body = body;
        if let Some(s) = model.sampling.to_body().as_object() {
            for (k, v) in s.clone() {
                body[k] = v;
            }
        }
        let mut nid = 0u64;
        let mut hooks = AgentHooks {
            on_event: &mut |ev: Hook| {
                match ev {
                    Hook::Text(t) => print!("[TXT]{t}"),
                    Hook::Thought(t) => print!("[TH]{t}"),
                    other => {
                        let u = hook_update(other, &mut nid);
                        eprintln!("[hook] {u}");
                    }
                }
            },
        };
        match llama::chat_stream(&model, &body, hooks.on_event) {
            Ok((msg, usage)) => println!("\nMSG={}\nUSAGE={}", msg, usage),
            Err(e) => println!("ERR={e}"),
        }
        return;
    }

    // --bridge PORT : TCP mode
    if args.len() >= 3 && args[1] == "--bridge" {
        let port: u16 = args[2].parse().expect("port");
        let term = Arc::new(AtomicBool::new(false));
        let intr = Arc::new(AtomicBool::new(false));
        signal_hook::flag::register(signal_hook::consts::SIGTERM, term.clone()).unwrap();
        signal_hook::flag::register(signal_hook::consts::SIGINT, intr.clone()).unwrap();
        std::thread::spawn(move || loop {
            if term.load(Ordering::Relaxed) || intr.load(Ordering::Relaxed) {
                std::process::exit(0);
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        });
        let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind");
        eprintln!("[argus] bridge listening on 0.0.0.0:{port} (config: {})", config::config_path().display());
        for stream in listener.incoming() {
            match stream {
                Ok(s) => {
                    let st = state.clone();
                    std::thread::spawn(move || {
                        let peer = s.peer_addr().ok();
                        let reader = BufReader::new(s.try_clone().expect("clone"));
                        let writer = BufWriter::new(s);
                        eprintln!("[argus] bridge client {peer:?} connected");
                        serve_conn(st, reader, writer);
                        eprintln!("[argus] bridge client {peer:?} disconnected");
                    });
                }
                Err(e) => eprintln!("[argus] accept error: {e}"),
            }
        }
        return;
    }

    // stdio mode: ACP NDJSON goes straight to stdout
    let stdin = std::io::stdin();
    let acp_out: Box<dyn Write + Send + 'static> = Box::new(std::io::stdout());
    eprintln!(
        "[argus] argus server ready (ACP v2, config: {}, models: {})",
        config::config_path().display(),
        state.cfg.models.keys().cloned().collect::<Vec<_>>().join(", ")
    );
    serve_conn(state.clone(), BufReader::new(stdin.lock()), acp_out);
}
