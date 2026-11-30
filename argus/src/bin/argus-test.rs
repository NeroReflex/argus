//! E2E test client for argus (ACP v2): initialize -> session/new -> prompt,
//! printing session/update notifications until the idle state_update (stopReason).
//! Env: ARGUS_BIN (path to argus binary), ACP_LLM_CONFIG, TEST_CWD, TEST_PROMPT.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;

fn main() {
    let bin = std::env::var("ARGUS_BIN").unwrap_or_else(|_| "../target/release/argus".into());
    let cfg = std::env::var("ACP_LLM_CONFIG").unwrap_or_else(|_| "../config.json".into());
    let cwd = std::env::var("TEST_CWD").unwrap_or_else(|_| "/tmp".into());
    let prompt = std::env::var("TEST_PROMPT").unwrap_or_else(|_| "Say hello in one short sentence. Do not use tools.".into());

    let mut env = std::env::vars().collect::<std::collections::HashMap<_, _>>();
    env.remove("LD_LIBRARY_PATH");
    env.insert("ACP_LLM_CONFIG".into(), cfg);
    let mut child: Child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .envs(&env)
        .spawn()
        .expect("spawn argus");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();

    let (tx, rx) = mpsc::channel::<Value>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if let Ok(l) = line {
                if let Ok(v) = serde_json::from_str::<Value>(l.trim()) {
                    let _ = tx.send(v);
                }
            }
        }
    });

    let send_req = |stdin: &mut std::process::ChildStdin, id: u64, method: &str, params: Value| {
        let msg = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        writeln!(stdin, "{}", msg).unwrap();
        stdin.flush().unwrap();
    };
    // returns (response for id, all notifications seen in between)
    let wait_resp = |rx: &mpsc::Receiver<Value>, id: u64, stdin: &mut std::process::ChildStdin| -> (Value, Vec<Value>) {
        let mut notes = Vec::new();
        loop {
            match rx.recv() {
                Ok(v) => {
                    if v.get("id").and_then(|x| x.as_u64()) == Some(id) {
                        return (v, notes);
                    }
                    if let Some(m) = v.get("method").and_then(|x| x.as_str()) {
                        if let Some(rid) = v.get("id") {
                            if m == "session/request_permission" {
                                let allow = v["params"]["options"].as_array().and_then(|o| {
                                    o.iter().find(|x| x["name"].as_str().map(|n| n.to_lowercase().contains("allow")).unwrap_or(false))
                                        .or_else(|| o.first())
                                }).cloned();
                                let resp = match allow {
                                    Some(o) => json!({"jsonrpc":"2.0","id":rid,"result":{"outcome":{"outcome":"selected","optionId":o["optionId"]}}}),
                                    None => json!({"jsonrpc":"2.0","id":rid,"result":{"outcome":{"outcome":"cancelled"}}}),
                                };
                                writeln!(stdin, "{}", resp).unwrap();
                                stdin.flush().unwrap();
                                continue;
                            }
                        }
                        if m == "session/update" {
                            notes.push(v.clone());
                            let u = &v["params"]["update"];
                            let su = u["sessionUpdate"].as_str().unwrap_or("");
                            match su {
                                "agent_message_chunk" => print!("[msg] {}", u["content"]["text"]),
                                "agent_thought_chunk" => print!("[think] {}", u["content"]["text"]),
                                "tool_call" => println!("\n[tool+] {} {}", u["title"], u.get("rawInput").map(|v| v.to_string()).unwrap_or_default()),
                                "tool_call_update" => println!("[tool] {} {}", u["toolCallId"], u["status"]),
                                "notice" => println!("[notice:{}] {}", u["severity"], u["title"]),
                                "subagent_update" => println!("[subagent] parent={} child={} title={:?}", v["params"]["sessionId"], u["sessionId"], u.get("title")),
                                "state_update" => println!("[state] {} stop={}", u["state"], u.get("stopReason").map(|v| v.to_string()).unwrap_or_default()),
                                _ => {}
                            }
                        }
                    }
                }
                Err(_) => panic!("server stdout closed"),
            }
        }
    };

    let t0 = std::time::Instant::now();
    send_req(&mut stdin, 1, "initialize", json!({
        "protocolVersion": 2,
        "clientCapabilities": {"fs": {"readTextFile": false, "writeTextFile": false}, "terminal": false},
        "clientInfo": {"name": "argus-test", "version": "0.0.2"},
    }));
    let (init, _) = wait_resp(&rx, 1, &mut stdin);
    println!("initialize ok, agent: {}", init["result"]["info"]);
    assert_eq!(init["result"]["protocolVersion"], 2, "server must answer protocolVersion 2");

    send_req(&mut stdin, 2, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    let (sess, _) = wait_resp(&rx, 2, &mut stdin);
    let sid = sess["result"]["sessionId"].as_str().unwrap().to_string();
    println!("session: {sid} configOptions: {}", sess["result"].get("configOptions").map(|v| v.to_string()).unwrap_or_default());

    send_req(&mut stdin, 3, "session/prompt", json!({
        "sessionId": sid,
        "prompt": [{"type": "text", "text": prompt}],
    }));
    let (presp, mut notes) = wait_resp(&rx, 3, &mut stdin);
    let mid = presp["result"]["messageId"].as_str().unwrap_or("").to_string();
    println!("\nprompt accepted, messageId={mid} (waiting for idle state_update)");

    // v2: completion arrives as a state_update notification with state=idle + stopReason
    let stop_reason = loop {
        match rx.recv() {
            Ok(v) => {
                if let Some(m) = v.get("method").and_then(|x| x.as_str()) {
                    if m == "session/update" {
                        notes.push(v.clone());
                        let u = &v["params"]["update"];
                        let su = u["sessionUpdate"].as_str().unwrap_or("");
                        if su == "state_update" && u["state"] == "idle" {
                            break u.get("stopReason").and_then(|x| x.as_str()).unwrap_or("?").to_string();
                        }
                        if su == "agent_message_chunk" { print!("[msg] {}", u["content"]["text"]); }
                        else if su == "agent_thought_chunk" { print!("[think] {}", u["content"]["text"]); }
                        else if su == "tool_call" { println!("\n[tool+] {} {}", u["title"], u.get("rawInput").map(|v| v.to_string()).unwrap_or_default()); }
                        else if su == "tool_call_update" { println!("[tool] {} {}", u["toolCallId"], u["status"]); }
                        else if su == "notice" { println!("[notice:{}] {}", u["severity"], u["title"]); }
                        else if su == "subagent_update" { println!("[subagent] parent={} child={} title={:?}", v["params"]["sessionId"], u["sessionId"], u.get("title")); }
                    }
                }
            }
            Err(_) => break "stdout-closed".to_string(),
        }
    };
    println!(
        "\nprompt done in {:.1}s stopReason={} notifications={}",
        t0.elapsed().as_secs_f32(),
        stop_reason,
        notes.len()
    );
    let _ = child.kill();
    let _ = child.wait();
}
