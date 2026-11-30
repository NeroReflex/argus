//! The tool-use agent loop, with anti-loop / tool-discipline guards,
//! a todo list, warden preflight on shell commands, and model-based compaction.
use crate::config::{AcpConfig, Compaction, ModelConfig, OverseerConfig};
use crate::llama::{chat_simple_timeout, chat_stream, Hook, LlamaManager};
use crate::overseer::{self, Preflight};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct AgentHooks<'a> {
    pub on_event: &'a mut dyn FnMut(Hook),
}

pub struct AgentResult {
    pub turns: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub stop_reason: String,
    /// final assistant text (used as the subagent's answer when this run is a child)
    pub final_text: String,
    /// full conversation (without the system message) for session persistence
    pub messages: Vec<Value>,
}

/// Where a (possibly nested) agent run should stream its ACP session/updates.
/// `depth` 0 = root session; children are announced to the client as subagents
/// via `subagent_update` and their updates are routed under the child session id.
pub struct SubagentCtx {
    pub out: Arc<Mutex<dyn std::io::Write + Send + 'static>>,
    pub session_id: String,
    pub depth: u32,
    /// total subagents spawned by the root session (cap, shared with children)
    pub spawned: Arc<Mutex<u32>>,
}

pub const MAX_SUBAGENT_DEPTH: u32 = 1;
pub const MAX_SUBAGENTS_PER_SESSION: u32 = 8;

/// Send one ACP `session/update` notification.
pub fn send_update(out: &Arc<Mutex<dyn std::io::Write + Send + 'static>>, session_id: &str, update: Value) {
    let msg = json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": session_id, "update": update}
    });
    if let Ok(mut o) = out.lock() {
        let _ = writeln!(o, "{}", msg);
        let _ = o.flush();
    }
}

/// Map an agent Hook to its ACP v2 session/update payload.
pub fn hook_update(ev: Hook, next_id: &mut u64) -> Value {
    let nid = |next_id: &mut u64| {
        *next_id = next_id.wrapping_add(1);
        format!("x{}", *next_id)
    };
    match ev {
        Hook::Text(t) => json!({"sessionUpdate":"agent_message_chunk","messageId":nid(next_id),"content":{"type":"text","text":t}}),
        Hook::Thought(t) => json!({"sessionUpdate":"agent_thought_chunk","messageId":nid(next_id),"content":{"type":"text","text":t}}),
        Hook::FinalAnswer(t) => json!({"sessionUpdate":"_final_answer","messageId":nid(next_id),"content":{"type":"text","text":t}}),
        Hook::Todos(list) => json!({"sessionUpdate":"_todos","todos":list}),
        Hook::ToolCall { id, title, kind, status, detail } => {
            let mut u = json!({"sessionUpdate": if status == "in_progress" {"tool_call"} else {"tool_call_update"},
                "toolCallId": id, "title": title, "kind": kind, "status": status});
            if let Some(d) = detail {
                if status == "in_progress" {
                    u["rawInput"] = json!(d);
                } else {
                    u["rawOutput"] = json!(d);
                }
            }
            u
        }
        Hook::Notice(t) => {
            let sev = if t.contains("BLOCK") { "error" } else if t.contains("WARN") || t.contains("warden") { "warning" } else { "info" };
            json!({"sessionUpdate":"notice","severity":sev,"title":trunc(&t, 1200)})
        }
    }
}

pub(crate) fn fmt_todos(todos: &[Value]) -> String {
    if todos.is_empty() {
        return "(empty — call the todo tool with action=write to record your plan)".to_string();
    }
    todos
        .iter()
        .map(|t| {
            format!(
                "- [{}] {} (id={}, priority={})",
                t["status"].as_str().unwrap_or("pending"),
                t["content"].as_str().unwrap_or(""),
                t["id"].as_str().unwrap_or(""),
                t["priority"].as_str().unwrap_or("medium")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn system_prompt(cwd: &str, todos: &[Value], can_spawn_subagents: bool) -> String {
    let subagent_rule = if can_spawn_subagents {
        " You may delegate well-scoped, independent subtasks to a subagent with the `spawn_subagent` tool \
         (the client sees it as a subagent session and its progress is streamed); you stay responsible for \
         verifying and integrating its result. Do not use it for the main task or to dodge work."
    } else {
        ""
    };
    format!(
        "You are an autonomous software-engineering agent running inside an editor. \
         Your workspace (cwd) is `{cwd}` — work there with RELATIVE paths; do not search the filesystem for it. \
         Use the dedicated tools instead of shell equivalents: read_file instead of `cat`/`head`/`tail`, \
         grep instead of `grep`/`find`, list_dir instead of `ls`, write_file/edit_file instead of heredocs, `sed`, `awk`. \
         Use the bash tool ONLY for things with no dedicated tool: running builds, tests, git, installing, executing programs. \
         Never re-run the exact same tool call with identical arguments — if the output did not change anything, \
         act on it, change approach, or call submit. \
         Plan briefly, implement, then run the project's own build/tests to check your work. \
         Maintain your todo list with the `todo` tool: write the plan up front (action=write), mark items \
         in_progress while working on them and completed when done; keep the list current as you go. \
         When the task is complete, call the `final_answer` tool ONCE with your complete final message \
         to the user — that message is shown to the user as the FINAL, clearly-marked answer. \
         If you cannot progress further and have no answer, call `submit` instead. \
         Keep changes minimal and focused. Do not modify test or verifier files.{subagent_rule} \
         \n\nCurrent todo list:\n{}",
        fmt_todos(todos)
    )
}

fn tools_spec(can_spawn_subagents: bool) -> Value {
    let t = |name: &str, desc: &str, props: Value, req: Vec<&str>| json!({
        "type":"function",
        "function":{"name":name,"description":desc,"parameters":{"type":"object","properties":props,"required":req}}
    });
    let mut tools = vec![
        t("bash", "Run a shell command in the workspace. Returns exit code and output (truncated). Use ONLY when no dedicated tool fits (build/test/run); never for cat/ls/grep/find.", json!({"command":{"type":"string"}}), vec!["command"]),
        t("read_file", "Read a file (relative to workspace). Prefer this over `cat`.", json!({"path":{"type":"string"}}), vec!["path"]),
        t("write_file", "Write (create or overwrite) a file.", json!({"path":{"type":"string"},"content":{"type":"string"}}), vec!["path","content"]),
        t("edit_file", "Replace an exact string in a file. old_string must occur exactly once.", json!({"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}}), vec!["path","old_string","new_string"]),
        t("list_dir", "List a directory. Prefer this over `ls`.", json!({"path":{"type":"string","default":"."}}), vec![]),
        t("grep", "Recursive regex grep under a path. Prefer this over shell grep/find.", json!({"pattern":{"type":"string"},"path":{"type":"string","default":"."}}), vec!["pattern"]),
        t("todo", "Read or replace your todo list. action=\"read\" returns the current list; action=\"write\" replaces it with the given todos array. Keep it current: plan up front, mark in_progress/completed as you go.", json!({
            "action": {"type":"string","enum":["read","write"]},
            "todos": {"type":"array","items":{"type":"object","properties":{
                "id":{"type":"string"},
                "content":{"type":"string"},
                "status":{"type":"string","enum":["pending","in_progress","completed"]},
                "priority":{"type":"string","enum":["low","medium","high"]}
            },"required":["id","content","status"]}}
        }), vec!["action"]),
        t("final_answer", "Call ONCE when the task is done, with your complete final message to the user in `message`. This message is shown to the user as the FINAL answer (clearly marked). Do not call it while work is still in progress.", json!({"message":{"type":"string","description":"The complete final answer to show to the user."}}), vec!["message"]),
        t("submit", "Call when you cannot progress further and have no final answer to give.", json!({}), vec![]),
    ];
    if can_spawn_subagents {
        tools.insert(7, t(
            "spawn_subagent",
            "Delegate a self-contained, well-scoped subtask to a subagent (a child ACP session the client sees as a subagent and whose progress is streamed live). Good for independent exploration/drafting that would bloat your own context (e.g. 'find all callers of X and summarize their assumptions', 'draft a test file for Y'). The subagent gets the same tools; its final answer comes back as this tool's result. You remain responsible for checking and integrating the result. Do NOT use it for the main task, and do not chain subagents.",
            json!({
                "task": {"type":"string", "description":"Full, self-contained instructions for the subagent, including what to read and exactly what to return."},
                "cwd": {"type":"string", "description":"Optional working directory for the subagent (absolute or relative to the workspace); defaults to the workspace."}
            }),
            vec!["task"],
        ));
    }
    json!(tools)
}

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        // never slice inside a multi-byte char (e.g. '▼' is 3 bytes) — that panics
        let mut end = n.min(s.len());
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}... [truncated {} bytes]", &s[..end], s.len() - end)
    }
}

/// Detect shell equivalents of dedicated tools inside a bash command.
fn shell_equiv_hint(cmd: &str) -> Option<&'static str> {
    let words: Vec<&str> = cmd.split_whitespace().collect();
    for w in &words {
        let b = Path::new(w).file_name().and_then(|s| s.to_str()).unwrap_or(*w);
        match b {
            "cat" | "head" | "tail" | "less" | "more" => return Some("read_file"),
            "ls" | "ll" => return Some("list_dir"),
            "grep" | "egrep" | "fgrep" | "find" | "rg" => return Some("grep"),
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------------------
// tool_call/cancel: live child processes by toolCallId, so a cancel kills the
// actual running command (e.g. a long bash) instead of just stopping the loop
// ---------------------------------------------------------------------------

static TOOL_PROCS: std::sync::OnceLock<Mutex<HashMap<String, std::sync::Arc<Mutex<std::process::Child>>>>> = std::sync::OnceLock::new();

fn tool_procs() -> &'static Mutex<HashMap<String, std::sync::Arc<Mutex<std::process::Child>>>> {
    TOOL_PROCS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn cancel_tool_call(tool_call_id: &str) {
    if let Some(c) = tool_procs().lock().unwrap().remove(tool_call_id) {
        let mut c = c.lock().unwrap();
        let _ = c.kill();
        let _ = c.wait();
        eprintln!("[argus] tool_call/cancel killed {tool_call_id}");
    }
}

fn exec_tool(name: &str, args: &Value, cwd: &str, bash_timeout_sec: u64, tool_call_id: &str) -> String {
    let p = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    match name {
        "bash" => {
            let command = p("command");
            let start = Instant::now();
            let mut child = match Command::new("bash")
                .arg("-c")
                .arg(&command)
                .current_dir(cwd)
                .env_remove("LD_LIBRARY_PATH")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => return format!("ERROR: {e}"),
            };
            let child = std::sync::Arc::new(Mutex::new(child));
            tool_procs().lock().unwrap().insert(tool_call_id.to_string(), child.clone());
            let deadline = Duration::from_secs(bash_timeout_sec);
            let result = loop {
                let mut ch = child.lock().unwrap();
                match ch.try_wait() {
                    Ok(Some(status)) => {
                        let mut out = String::new();
                        let mut err = String::new();
                        if let Some(mut so) = ch.stdout.take() {
                            use std::io::Read;
                            let _ = so.read_to_string(&mut out);
                        }
                        if let Some(mut se) = ch.stderr.take() {
                            use std::io::Read;
                            let _ = se.read_to_string(&mut err);
                        }
                        let code = status.code().unwrap_or(1);
                        break format!("exit={code}\n{}\n{}", trunc(&out, 8000), trunc(&err, 4000));
                    }
                    Ok(None) => {
                        if start.elapsed() > deadline {
                            let _ = ch.kill();
                            let _ = ch.wait();
                            break format!("ERROR: command timed out ({bash_timeout_sec}s)");
                        }
                        drop(ch);
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    Err(e) => break format!("ERROR: {e}"),
                }
            };
            tool_procs().lock().unwrap().remove(tool_call_id);
            result
        }
        "read_file" => {
            let path = Path::new(cwd).join(p("path"));
            match std::fs::read_to_string(&path) {
                Ok(c) => trunc(&c, 20000),
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "write_file" => {
            let path = Path::new(cwd).join(p("path"));
            let content = p("content");
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match std::fs::write(&path, &content) {
                Ok(_) => format!("wrote {} ({} bytes)", p("path"), content.len()),
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "edit_file" => {
            let path = Path::new(cwd).join(p("path"));
            let content = match std::fs::read_to_string(&path) {
                Ok(c) => c,
                Err(e) => return format!("ERROR: {e}"),
            };
            let old = p("old_string");
            let n = content.matches(&old).count();
            if n == 0 {
                return "ERROR: old_string not found".into();
            }
            if n > 1 {
                return format!("ERROR: old_string occurs {n} times; make it unique");
            }
            let new = content.replace(&old, &p("new_string"));
            match std::fs::write(&path, new) {
                Ok(_) => format!("edited {}", p("path")),
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "list_dir" => {
            let path = Path::new(cwd).join(args.get("path").and_then(|v| v.as_str()).unwrap_or("."));
            match std::fs::read_dir(&path) {
                Ok(rd) => {
                    let mut v: Vec<String> = rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect();
                    v.sort();
                    v.join("\n")
                }
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "grep" => {
            let pat = p("pattern");
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let out = Command::new("grep")
                .args(["-rnE", &pat, path])
                .current_dir(cwd)
                .env_remove("LD_LIBRARY_PATH")
                .output();
            match out {
                Ok(o) => {
                    let s = String::from_utf8_lossy(&o.stdout).to_string();
                    let e = String::from_utf8_lossy(&o.stderr).to_string();
                    trunc(&(if s.is_empty() { e } else { s }), 8000)
                }
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "submit" => "SUBMITTED".into(),
        _ => format!("ERROR: unknown tool {name}"),
    }
}

/// The `todo` tool: read or replace the agent's todo list.
fn exec_todo(args: &Value, todos: &mut Vec<Value>) -> String {
    let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("read");
    if action == "write" {
        let new = args.get("todos").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut clean: Vec<Value> = Vec::new();
        for t in new {
            let id = t.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let content = t.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if id.is_empty() || content.is_empty() {
                continue;
            }
            let status = t.get("status").and_then(|v| v.as_str()).unwrap_or("pending");
            let priority = t.get("priority").and_then(|v| v.as_str()).unwrap_or("medium");
            clean.push(json!({"id":id,"content":content,"status":status,"priority":priority}));
        }
        *todos = clean;
        format!("todo list updated ({} items):\n{}", todos.len(), fmt_todos(todos))
    } else {
        fmt_todos(todos)
    }
}

fn fmt_messages(msgs: &[Value]) -> String {
    let mut parts = Vec::new();
    for m in msgs {
        let role = m["role"].as_str().unwrap_or("?");
        let mut c = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            let calls: Vec<String> = tcs
                .iter()
                .map(|t| {
                    format!(
                        "{}({})",
                        t["function"]["name"].as_str().unwrap_or(""),
                        trunc(t["function"]["arguments"].as_str().unwrap_or(""), 150)
                    )
                })
                .collect();
            c = format!("{c} [calls: {}]", calls.join(", "));
        }
        parts.push(format!("{role}: {}", trunc(&c, 700)));
    }
    parts.join("\n")
}

/// Truncate fat fields in tail messages so system+summary+tail always fits:
/// tool outputs to 2000 chars, assistant reasoning (thinking) to 300 chars.
fn shrink_tail(tail: &mut Vec<Value>) {
    for m in tail.iter_mut() {
        if let Some(obj) = m.as_object_mut() {
            if obj.get("role").and_then(|v| v.as_str()) == Some("tool") {
                if let Some(c) = obj.get_mut("content") {
                    if let Some(s) = c.as_str() {
                        if s.len() > 2000 {
                            *c = Value::String(format!("{}...[{}]", &s[..2000], s.len() - 2000));
                        }
                    }
                }
            }
            if let Some(rc) = obj.get_mut("reasoning_content") {
                if let Some(s) = rc.as_str() {
                    if s.len() > 300 {
                        *rc = Value::String(format!("{}...", &s[..300]));
                    }
                }
            }
        }
    }
}

/// Model-based compaction. Keeps [system, original user task] verbatim, asks the
/// model to summarize the middle, and appends a safe tail. The summarizer is
/// explicitly told NOT to repeat the original user task, so the user prompt can
/// never be duplicated inside the compaction note (the classic misalignment).
fn compact(model: &ModelConfig, messages: &[Value], comp: &Compaction, n: u32) -> Result<Vec<Value>, String> {
    let len = messages.len();
    let mut tail_start = len.saturating_sub(comp.keep_tail).max(2);
    // a tail must not start with an orphaned tool result
    while tail_start < len && messages[tail_start]["role"] == "tool" {
        tail_start += 1;
    }
    // nor end on an assistant message whose tool calls were never answered
    if tail_start < len
        && messages[len - 1]["role"] == "assistant"
        && messages[len - 1]
            .get("tool_calls")
            .and_then(|t| t.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false)
    {
        tail_start = len;
    }
    let mid = &messages[2..tail_start];
    let tail = &messages[tail_start..];
    if mid.is_empty() {
        return Ok(messages.to_vec());
    }
    let sys = "You are a compaction engine for an autonomous coding agent. Summarize the transcript below \
               into a compact handoff note with: (1) goal, (2) what has been done (files read/edited, commands \
               run and their outcomes), (3) current state and open errors, (4) key decisions, (5) next steps. \
               Do NOT repeat, quote, or paraphrase the original user task — it is kept as a separate message and \
               must NOT appear in your summary. Under 400 words.";
    let mut body = json!({
        "model": "local",
        "messages": [
            {"role":"system","content": sys},
            {"role":"user","content": format!(
                "Transcript to summarize (oldest first; the original task is intentionally excluded):\n\n{}",
                fmt_messages(mid)
            )},
        ],
        "max_tokens": comp.max_tokens,
        "stream": false,
    });
    if let Some(s) = model.sampling.to_body().as_object() {
        for (k, v) in s.clone() {
            body[k] = v;
        }
    }
    if let Some(b) = body.as_object_mut() {
        b.insert("temperature".into(), json!(0.3));
        // thinking mode would burn the whole max_tokens budget on reasoning and
        // return an empty content — always disable it for the summary request
        b.insert("chat_template_kwargs".into(), json!({"enable_thinking": false}));
    }
    let resp = chat_simple_timeout(model, &body, comp.timeout_sec)?;
    let summary = resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if summary.is_empty() {
        return Err("model returned an empty summary".into());
    }
    let mut out = vec![
        messages[0].clone(),
        messages[1].clone(),
        json!({"role":"user","content": format!(
            "(Compaction #{n}: the history between the original task and the recent messages was summarized to fit \
             the context window. The original task in the first user message is still active — do NOT repeat or \
             re-ask it; continue from this summary.)\n\n{summary}"
        )}),
    ];
    // keep the tail, but shrink fat fields so system+summary+tail always fit
    let mut tail = tail.to_vec();
    shrink_tail(&mut tail);
    let mut out = vec![
        messages[0].clone(),
        messages[1].clone(),
        json!({"role":"user","content": format!(
            "(Compaction #{n}: the history between the original task and the recent messages was summarized to fit \
             the context window. The original task in the first user message is still active — do NOT repeat or \
             re-ask it; continue from this summary.)\n\n{summary}"
        )}),
    ];
    out.extend(tail);
    Ok(out)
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

pub fn run_agent(
    cwd: &str,
    model: &ModelConfig,
    cfg: &AcpConfig,
    manager: &Arc<LlamaManager>,
    user_text: &str,
    hooks: &mut AgentHooks,
    abort: &AtomicBool,
    sub: Option<&SubagentCtx>,
    history: Vec<Value>,
) -> AgentResult {
    let depth = sub.map(|s| s.depth).unwrap_or(0);
    let can_spawn = depth < MAX_SUBAGENT_DEPTH && sub.is_some();
    let mut turns = 0u32;
    let mut submitted = false;
    let mut idle = 0u32;
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut last_pt = 0u64;
    let mut compactions = 0u32;
    let mut todos: Vec<Value> = Vec::new();
    let mut call_counts: HashMap<(String, String), usize> = HashMap::new();
    let mut last_results: Vec<String> = Vec::new();
    let mut subagent_log: Vec<String> = Vec::new();
    let mut final_text = String::new();
    let mut final_given = false;
    let mut recalls = 0u32;
    let ctx = model.ctx_size();
    let mut messages: Vec<Value> = if history.is_empty() {
        vec![
            json!({"role":"system","content":system_prompt(cwd, &todos, can_spawn)}),
            json!({"role":"user","content":user_text}),
        ]
    } else {
        // resumed session: system prompt + stored history + the new user message
        let mut m = vec![json!({"role":"system","content":system_prompt(cwd, &todos, can_spawn)})];
        m.extend(history);
        m.push(json!({"role":"user","content":user_text}));
        m
    };
    // Resolve the warden ("overseer"). With `reuseModel` (the safe default) the
    // review goes to the already-running main server between turns — no second
    // server, no shared-GPU conflict. A standalone warden profile must be a
    // different live `url` server; argus only waits (bounded) for it in the
    // background and never spawns anything.
    let warden: Option<(&OverseerConfig, &ModelConfig)> = match cfg.overseer.as_ref().filter(|o| o.enabled) {
        Some(ov) => match ov.resolve_model(cfg) {
            Ok(wm) => {
                let same_server = wm.base_url() == model.base_url();
                if !same_server && !manager.is_healthy(wm) {
                    let mgr = manager.clone();
                    let m2 = wm.clone();
                    let timeout = ov.spawn_timeout_sec;
                    std::thread::spawn(move || {
                        if let Err(e) = mgr.ensure_running_with_timeout("overseer", &m2, timeout) {
                            eprintln!("[argus] warden server unavailable, continuing without reviews: {e}");
                        }
                    });
                }
                Some((ov, wm))
            }
            Err(e) => {
                (hooks.on_event)(Hook::Notice(format!("warden disabled: {e}")));
                None
            }
        },
        None => None,
    };

    while turns < cfg.agent.max_turns && !submitted && !abort.load(Ordering::Relaxed) {
        turns += 1;
        // keep the system message fresh (it carries the live todo list)
        messages[0] = json!({"role":"system","content":system_prompt(cwd, &todos, can_spawn)});
        // near the turn limit, force wrap-up: long-horizon tasks must end with a
        // visible final answer, not silently hit max_turn_requests
        if !final_given && turns + 2 >= cfg.agent.max_turns {
            messages.push(json!({"role":"user","content":format!("(system note: turn {turns} of max {} — the turn limit is almost reached. Do NOT start new work. Call `final_answer` NOW with a complete summary: what was built, verification evidence (build/tests run and their output), and what remains undone.)", cfg.agent.max_turns)}));
        }
        // model-based compaction when the context window fills: the original user
        // task (messages[1]) stays its own message and is never summarized into
        // the compaction note, so it cannot be duplicated/misaligned
        let comp = &cfg.agent.compaction;
        if last_pt > (ctx as u64) * (comp.at_percent as u64) / 100 && messages.len() > comp.keep_tail + 6 {
            match compact(model, &messages, comp, compactions + 1) {
                Ok(new_msgs) => {
                    compactions += 1;
                    last_pt = 0;
                    (hooks.on_event)(Hook::Notice(format!(
                        "context compacted (#{compactions}): history summarized by the model, original task kept as first user message"
                    )));
                    messages = new_msgs;
                }
                Err(e) => {
                    // fallback: mechanical head+tail compression, so the context still
                    // shrinks even if the model cannot summarize (never rely on
                    // server-side KV eviction — that is what causes misalignment)
                    let tail_n = comp.keep_tail;
                    let mut tail: Vec<Value> = messages.split_off(messages.len().saturating_sub(tail_n).max(2));
                    while !tail.is_empty() && tail[0]["role"] == "tool" {
                        tail.remove(0);
                    }
                    shrink_tail(&mut tail);
                    messages = vec![
                        messages[0].clone(),
                        messages[1].clone(),
                        json!({"role":"user","content":"(system note: the context limit was reached and summarization failed, so the middle of the transcript was dropped. The original task in the first user message is still active — continue from the recent messages below.)"}),
                    ];
                    messages.extend(tail);
                    last_pt = 0;
                    (hooks.on_event)(Hook::Notice(format!("compaction failed ({e}); dropped the middle of the transcript as a fallback")));
                }
            }
        }

        let mut body = json!({
            "model": "local",
            "messages": messages,
            "tools": tools_spec(can_spawn),
            "tool_choice": "auto",
            "max_tokens": cfg.agent.max_tokens_per_turn,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if let Some(s) = model.sampling.to_body().as_object() {
            for (k, v) in s {
                body[k.clone()] = v.clone();
            }
        }
        let (msg, usage) = match chat_stream(model, &body, hooks.on_event) {
            Ok(v) => v,
            Err(e) => {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                // context overflow: compact immediately — last_pt is stale on
                // failures, so the regular trigger alone would never fire and the
                // loop would spin on http 400 until maxTurns
                if e.contains("exceeds the available context size") && messages.len() > comp.keep_tail + 6 {
                    match compact(model, &messages, comp, compactions + 1) {
                        Ok(new_msgs) => {
                            compactions += 1;
                            last_pt = 0;
                            (hooks.on_event)(Hook::Notice(format!("context compacted (#{compactions}) after overflow: history summarized by the model, original task kept")));
                            messages = new_msgs;
                        }
                        Err(e2) => {
                            let tail_n = comp.keep_tail;
                            let mut tail: Vec<Value> = messages.split_off(messages.len().saturating_sub(tail_n).max(2));
                            while !tail.is_empty() && tail[0]["role"] == "tool" {
                                tail.remove(0);
                            }
                            shrink_tail(&mut tail);
                            messages = vec![
                                messages[0].clone(),
                                messages[1].clone(),
                                json!({"role":"user","content":"(system note: the context limit was reached, so the middle of the transcript was dropped. The original task in the first user message is still active — continue from the recent messages below.)"}),
                            ];
                            messages.extend(tail);
                            last_pt = 0;
                            (hooks.on_event)(Hook::Notice(format!("compaction after overflow failed ({e2}); dropped the middle of the transcript as a fallback")));
                        }
                    }
                }
                (hooks.on_event)(Hook::Notice(format!("request failed: {e}; retrying")));
                messages.push(json!({"role":"user","content":format!("(system note: previous request failed: {e}. Please continue.)")}));
                continue;
            }
        };
        pt += usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        last_pt = usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        ct += usage.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
            if !c.is_empty() {
                final_text = c.to_string();
            }
        }
        messages.push(msg.clone());

        let tcs = msg.get("tool_calls").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        if tcs.is_empty() {
            idle += 1;
            // push a user nudge so the message list never ends in two consecutive
            // assistant messages (llama-server rejects that with http 400)
            let nudge = if !final_given {
                "(system note: you replied without calling any tool. If the task is done, call the `final_answer` tool \
                 with your complete final message to the user — that message is shown to the user as the FINAL answer. \
                 Otherwise continue working with the appropriate tool.)"
            } else {
                "(system note: you replied without calling any tool. Continue working — call the appropriate tool.)"
            };
            messages.push(json!({"role":"user","content":nudge}));
            if idle >= 3 {
                // automatic recall: the model stopped without a final answer —
                // remind it about the final_answer tool (bounded, no overseer involved)
                if !final_given && recalls < 2 {
                    recalls += 1;
                    idle = 0;
                    messages.push(json!({"role":"user","content":"(system note: you stopped without calling `final_answer`. You MUST now call the `final_answer` tool with your complete final message to the user — it is shown to the user as the final, clearly-marked result. Plain-text replies are not shown as the final answer. Do not reply with plain text.)"}));
                } else {
                    break;
                }
            }
        } else {
            idle = 0;
        }
        for tc in &tcs {
            let fname = tc["function"]["name"].as_str().unwrap_or("").to_string();
            let fargs_raw = tc["function"]["arguments"].as_str().unwrap_or("{}").to_string();
            let fargs: Value = serde_json::from_str(&fargs_raw).unwrap_or(json!({}));
            let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if fname == "submit" {
                submitted = true;
                (hooks.on_event)(Hook::ToolCall { id, title: "submit".into(), kind: "execute".into(), status: "completed".into(), detail: None });
                continue;
            }
            if fname == "final_answer" {
                let m = fargs.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
                // HARD SAFEGUARD (software, not overseer): final_answer is rejected
                // while any todo item is still pending or in_progress
                let open: Vec<&Value> = todos
                    .iter()
                    .filter(|t| {
                        let st = t["status"].as_str().unwrap_or("pending");
                        st == "pending" || st == "in_progress"
                    })
                    .collect();
                if !open.is_empty() {
                    let names: Vec<String> = open.iter().map(|t| format!("[{}] {}", t["status"].as_str().unwrap_or("?"), t["content"].as_str().unwrap_or(""))).collect();
                    let why = format!("final_answer BLOCKED: {} todo item(s) not completed: {}", open.len(), names.join("; "));
                    (hooks.on_event)(Hook::Notice(format!("⚠️ {why}")));
                    (hooks.on_event)(Hook::ToolCall { id: id.clone(), title: "final_answer".into(), kind: "execute".into(), status: "failed".into(), detail: Some(why.clone()) });
                    messages.push(json!({"role":"tool","tool_call_id":id,"name":fname,"content":format!("ERROR: {why}. Mark the open todos completed (or remove them) with the todo tool before calling final_answer.")}));
                    continue;
                }
                if !m.is_empty() {
                    final_text = m.clone();
                    final_given = true;
                }
                submitted = true;
                // stream the final answer as a distinct, prominently-marked update
                (hooks.on_event)(Hook::FinalAnswer(m));
                (hooks.on_event)(Hook::ToolCall { id: id.clone(), title: "final_answer".into(), kind: "execute".into(), status: "completed".into(), detail: None });
                messages.push(json!({"role":"tool","tool_call_id":id,"name":fname,"content":"FINAL ANSWER delivered to the user"}));
                continue;
            }
            (hooks.on_event)(Hook::ToolCall {
                id: id.clone(),
                title: fname.clone(),
                kind: if fname == "bash" { "execute".into() } else { "edit".into() },
                status: "in_progress".into(),
                detail: Some(trunc(&fargs_raw, 300)),
            });
            // warden preflight: review every bash command BEFORE running it
            let mut blocked: Option<String> = None;
            let mut warn_note: Option<String> = None;
            if fname == "bash" {
                if let Some((ov, wm)) = warden {
                    if ov.preflight_commands {
                        let cmd = fargs.get("command").and_then(|v| v.as_str()).unwrap_or("");
                        if manager.is_healthy(wm) {
                            match overseer::preflight(ov, wm, cmd, cwd) {
                                Ok(Preflight::Ok) => {}
                                Ok(Preflight::Warn(w)) => {
                                    (hooks.on_event)(Hook::Notice(format!("warden preflight WARN: {w}")));
                                    warn_note = Some(format!("(warden preflight warning: {w})"));
                                }
                                Ok(Preflight::Block(b)) => {
                                    (hooks.on_event)(Hook::Notice(format!("warden BLOCKED command `{}`: {b}", trunc(cmd, 120))));
                                    // ask the user whether to run the blocked command anyway
                                    let mut run_anyway = false;
                                    if let Some(s) = sub {
                                        let schema = json!({
                                            "type": "object",
                                            "properties": {
                                                "run_anyway": {"type": "boolean", "description": "Run the warden-blocked command anyway"}
                                            },
                                            "required": ["run_anyway"]
                                        });
                                        let msg = format!("Warden blocked this command:\n```\n{}\n```\nReason: {b}\nRun it anyway?", trunc(cmd, 400));
                                        if let Some(resp) = crate::elicit(&s.out, &s.session_id, &msg, schema) {
                                            if resp.get("action").and_then(|v| v.as_str()) == Some("accept") {
                                                run_anyway = resp.get("content").and_then(|c| c.get("run_anyway")).and_then(|v| v.as_bool()).unwrap_or(false);
                                            }
                                        }
                                    }
                                    if run_anyway {
                                        warn_note = Some(format!("(warden had blocked this command: {b} — user approved running it anyway)"));
                                    } else {
                                        blocked = Some(b);
                                    }
                                }
                                Err(e) => {
                                    (hooks.on_event)(Hook::Notice(format!("warden preflight failed: {e} (running command anyway)")));
                                }
                            }
                        }
                    }
                }
            }
            let result = if let Some(b) = &blocked {
                format!("BLOCKED by warden preflight: {b}\nThe command was NOT executed. Choose a safer approach.")
            } else if fname == "spawn_subagent" {
                match run_subagent(sub, model, cfg, manager, cwd, &fargs, abort) {
                    Ok((res, log_line)) => {
                        subagent_log.push(log_line);
                        res
                    }
                    Err(e) => format!("ERROR: {e}"),
                }
            } else if fname == "todo" {
                let r = exec_todo(&fargs, &mut todos);
                // live todo widget for the client
                (hooks.on_event)(Hook::Todos(todos.clone()));
                r
            } else {
                exec_tool(&fname, &fargs, cwd, cfg.agent.bash_timeout_sec, &id)
            };
            (hooks.on_event)(Hook::ToolCall {
                id: id.clone(),
                title: fname.clone(),
                kind: if fname == "bash" { "execute".into() } else { "edit".into() },
                status: "completed".into(),
                detail: Some(trunc(&result, 500)),
            });

            // anti-loop guards
            let key = (fname.clone(), fargs_raw.clone());
            let count = call_counts.entry(key).or_insert(0);
            *count += 1;
            let mut notes: Vec<String> = Vec::new();
            if let Some(w) = warn_note {
                notes.push(w);
            }
            if *count >= 2 {
                notes.push(format!(
                    "(system note: you already called {fname} with identical arguments {} time(s) and got the same result. Do NOT repeat it — act on the output, change approach, or call submit.)",
                    *count
                ));
            }
            if fname == "bash" {
                if let Some(cmd) = fargs.get("command").and_then(|v| v.as_str()) {
                    if let Some(tool) = shell_equiv_hint(cmd) {
                        notes.push(format!(
                            "(system note: use the dedicated `{tool}` tool instead of the shell equivalent in: `{}`)",
                            trunc(cmd, 120)
                        ));
                    }
                }
            }
            last_results.push(result.clone());
            if last_results.len() > 3 {
                last_results.remove(0);
            }
            if last_results.len() == 3 && last_results[0] == last_results[1] && last_results[1] == last_results[2] {
                notes.push("(system note: the last 3 tool results are identical — you are stuck in a loop. Change strategy or call submit.)".into());
            }
            for n in notes {
                (hooks.on_event)(Hook::Notice(n.clone()));
                messages.push(json!({"role":"user","content":n}));
            }
            messages.push(json!({"role":"tool","tool_call_id":id,"name":fname,"content":trunc(&result, 8000)}));
        }

        // overseer review every K turns — never blocks the loop: skipped while the
        // warden server is unhealthy, and each request is bounded by reviewTimeoutSec.
        // The warden also sees the subagent log so it can check delegation quality.
        if let Some((ov, wm)) = warden {
            if turns % ov.review_every_turns == 0 && !submitted && !abort.load(Ordering::Relaxed) {
                if !manager.is_healthy(wm) {
                    (hooks.on_event)(Hook::Notice("warden: server not healthy, skipping review".into()));
                } else {
                    match overseer::review(ov, wm, &messages, &todos, &subagent_log) {
                        Ok(Some(note)) => {
                            (hooks.on_event)(Hook::Notice(format!("warden: {note}")));
                            messages.push(json!({"role":"user","content":format!("(warden review: {note})")}));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            (hooks.on_event)(Hook::Notice(format!("warden review failed: {e} (continuing without it)")));
                        }
                    }
                }
            }
        }
    }
    // GUARANTEED final answer: if the loop ended without the model calling
    // final_answer (turn limit / abort / submit with empty message), synthesize a
    // clearly-marked one from the last assistant message so the user always sees a
    // final block instead of a bare "done: max_turn_requests".
    if final_text.is_empty() {
        let last_assistant = messages.iter().rev()
            .find(|m| m["role"].as_str() == Some("assistant"))
            .and_then(|m| m["content"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        final_text = if !last_assistant.is_empty() {
            format!("⚠️ No `final_answer` was called before the run ended — showing the last message instead.\n\n{last_assistant}")
        } else {
            format!("⚠️ Run ended after {turns} turn(s) without a `final_answer` call. See the tool-call transcript above for what was done.")
        };
        (hooks.on_event)(Hook::FinalAnswer(final_text.clone()));
    }
    AgentResult {
        turns,
        prompt_tokens: pt,
        completion_tokens: ct,
        stop_reason: if submitted {
            "end_turn".into()
        } else if abort.load(Ordering::Relaxed) {
            "cancelled".into()
        } else {
            "max_turn_requests".into()
        },
        final_text,
        messages: messages[1..].to_vec(),
    }
}

/// Run a subagent (child ACP session) for a `spawn_subagent` tool call.
/// Announces the child via `subagent_update` on the parent session, streams the
/// child's updates under the child session id, then reports the child's idle state.
/// Returns (tool result for the parent, one-line log entry for the warden).
fn run_subagent(
    sub: Option<&SubagentCtx>,
    model: &ModelConfig,
    cfg: &AcpConfig,
    manager: &Arc<LlamaManager>,
    parent_cwd: &str,
    fargs: &Value,
    abort: &AtomicBool,
) -> Result<(String, String), String> {
    let ctx = sub.ok_or("subagents are not available in this session")?;
    if ctx.depth >= MAX_SUBAGENT_DEPTH {
        return Err("subagents cannot spawn further subagents (depth limit 1)".into());
    }
    {
        let mut n = ctx.spawned.lock().unwrap();
        if *n >= MAX_SUBAGENTS_PER_SESSION {
            return Err(format!("subagent limit ({MAX_SUBAGENTS_PER_SESSION}) reached for this session"));
        }
        *n += 1;
    }
    let task = fargs.get("task").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if task.is_empty() {
        return Err("spawn_subagent requires a non-empty 'task'".into());
    }
    let child_cwd = match fargs.get("cwd").and_then(|v| v.as_str()) {
        Some(c) if !c.is_empty() => {
            let p = Path::new(c);
            if p.is_absolute() {
                c.to_string()
            } else {
                Path::new(parent_cwd).join(c).to_string_lossy().to_string()
            }
        }
        _ => parent_cwd.to_string(),
    };
    let child_sid = format!("{:032x}", rand_id());
    // announce the subagent on the PARENT session (ACP v2 subagent_update)
    send_update(&ctx.out, &ctx.session_id, json!({
        "sessionUpdate": "subagent_update",
        "sessionId": child_sid,
        "title": trunc(&task, 100),
        "description": trunc(&task, 500),
        "capabilities": {"cancel": {}},
        "cwd": child_cwd,
    }));
    // child session goes running
    send_update(&ctx.out, &child_sid, json!({"sessionUpdate":"state_update","state":"running"}));
    let child_ctx = SubagentCtx {
        out: ctx.out.clone(),
        session_id: child_sid.clone(),
        depth: ctx.depth + 1,
        spawned: ctx.spawned.clone(),
    };
    let out2 = ctx.out.clone();
    let csid = child_sid.clone();
    let mut nid = 0u64;
    let mut cb = move |ev: Hook| send_update(&out2, &csid, hook_update(ev, &mut nid));
    let mut child_hooks = AgentHooks { on_event: &mut cb };
    let res = run_agent(&child_cwd, model, cfg, manager, &task, &mut child_hooks, abort, Some(&child_ctx), Vec::new());
    // child goes idle, and the parent's subagent entry mirrors that state
    send_update(&ctx.out, &child_sid, json!({"sessionUpdate":"state_update","state":"idle","stopReason":res.stop_reason,"background":[]}));
    send_update(&ctx.out, &ctx.session_id, json!({
        "sessionUpdate": "subagent_update",
        "sessionId": child_sid,
        "state": {"state":"idle","stopReason":res.stop_reason},
    }));
    let log_line = format!(
        "subagent {child_sid} task=\"{}\" cwd={} -> stop={} turns={} tok={}/{} answer=\"{}\"",
        trunc(&task, 120),
        child_cwd,
        res.stop_reason,
        res.turns,
        res.prompt_tokens,
        res.completion_tokens,
        trunc(&res.final_text, 300)
    );
    let result = format!(
        "subagent {child_sid} finished (stop={}, {} turns). Its final answer:\n\n{}",
        res.stop_reason,
        res.turns,
        trunc(&res.final_text, 6000)
    );
    Ok((result, log_line))
}
