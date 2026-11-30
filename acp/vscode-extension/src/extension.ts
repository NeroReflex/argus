import * as vscode from "vscode";
import * as path from "path";
import * as fs from "fs";
import { spawn, ChildProcess } from "child_process";
import { Readable, Writable } from "stream";
// ACP v2 API lives under /experimental/v2 — the package root exports the v1 API
// (PROTOCOL_VERSION = 1), which silently drops v2-only session updates.
import {
  client,
  ndJsonStream,
  AGENT_METHODS,
  CLIENT_METHODS,
  PROTOCOL_VERSION,
} from "@agentclientprotocol/sdk/experimental/v2";

// Resolve the acp server directory: setting > workspace detection > known path.
const SETTING_DIR = "acpLocalLlm.serverDir";
const SETTING_CONFIG = "acpLocalLlm.configPath";

let child: ChildProcess | null = null;
let conn: any = null;
let session: any = null;
let statusBar: vscode.StatusBarItem;
let output: vscode.OutputChannel;
let view: vscode.WebviewView | null = null;
// active native Chat request (chat participant) receiving session updates
let activeStream: vscode.ChatResponseStream | null = null;
let activeLm: vscode.Progress<vscode.LanguageModelResponsePart> | null = null;
let pendingDone: ((stopReason: string) => void) | null = null;
let thoughtBuf = "";

function acpDir(ctx: vscode.ExtensionContext): string {
  const cfg = vscode.workspace.getConfiguration("acpLocalLlm");
  const explicit = cfg.get<string>(SETTING_DIR);
  if (explicit) return explicit;
  const ws = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  if (ws) {
    const asAcp = path.join(ws, "acp");
    if (fs.existsSync(path.join(asAcp, "..", "argus", "target", "release", "argus"))) return asAcp;
    if (fs.existsSync(path.join(ws, "argus", "target", "release", "argus"))) return ws;
  }
  const known = "/mmc/denis/bench/acp";
  if (fs.existsSync(path.join(known, "..", "argus", "target", "release", "argus"))) return known;
  return path.join(ctx.extensionUri.fsPath, "..");
}

function configPath(ctx: vscode.ExtensionContext): string {
  const cfg = vscode.workspace.getConfiguration("acpLocalLlm");
  const explicit = cfg.get<string>(SETTING_CONFIG);
  if (explicit) return explicit;
  const dir = acpDir(ctx);
  const local = path.join(dir, "config.json");
  if (fs.existsSync(local)) return local;
  const argusCfg = path.join(dir, "..", "argus", "config.json");
  if (fs.existsSync(argusCfg)) return argusCfg;
  return local;
}

function readConfig(ctx: vscode.ExtensionContext): any {
  return JSON.parse(fs.readFileSync(configPath(ctx), "utf8"));
}

function setStatus(text: string) {
  statusBar.text = `$(hubot) ACP LLM: ${text}`;
  statusBar.show();
  pushStatus();
}

function pushStatus() {
  view?.webview.postMessage({
    type: "status",
    running: !!child,
    text: `agent server: ${child ? "running (pid " + child.pid + ")" : "stopped"}\nsession: ${session ? session.sessionId : "none"}`,
  });
}

// ---------------------------------------------------------------------------
// ACP connection: the agent (argus) runs as a child process over stdio NDJSON,
// per the official ACP transport model.
// ---------------------------------------------------------------------------

async function startServer(ctx: vscode.ExtensionContext) {
  if (child) {
    vscode.window.showInformationMessage("ACP agent server already running.");
    return;
  }
  const dir = acpDir(ctx);
  const rustBinCandidates = [
    path.join(dir, "target", "release", "argus"),
    path.join(dir, "..", "argus", "target", "release", "argus"),
  ];
  const rustBin = rustBinCandidates.find((p) => fs.existsSync(p));
  if (!rustBin) {
    vscode.window.showErrorMessage(
      `argus binary not found (looked in ${rustBinCandidates.join(", ")}). ` +
        `Build it with: cd /mmc/denis/bench/argus && cargo build --release — ` +
        `or set acpLocalLlm.serverDir in settings (resolved serverDir: ${dir}).`,
    );
    return;
  }
  const env: NodeJS.ProcessEnv = { ...process.env };
  delete env.LD_LIBRARY_PATH;
  env.ACP_LLM_CONFIG = configPath(ctx);
  child = spawn(rustBin, [], { env, stdio: ["pipe", "pipe", "pipe"] });
  child.stderr?.on("data", (d) => output.appendLine(`[server] ${d}`));
  child.on("exit", (code) => {
    output.appendLine(`[server] exited code=${code}`);
    child = null;
    conn = null;
    session = null;
    setStatus("stopped");
  });

  const stream = ndJsonStream(
    Writable.toWeb(child.stdin!) as any,
    Readable.toWeb(child.stdout!) as any,
  );

  const app = client();
  app.onNotification(CLIENT_METHODS.session_update, (c: any) => {
    const u = c.params.update;
    const sid: string = c.params.sessionId ?? "";
    if (u.sessionUpdate === "state_update" && u.state === "idle" && u.stopReason) {
      if (sid === (session?.sessionId ?? sid)) {
        setStatus(u.stopReason === "error" ? "error" : "idle");
        view?.webview.postMessage({ type: "done", stopReason: u.stopReason });
      }
      if (activeStream && thoughtBuf) flushThoughts(activeStream);
      if (pendingDone) {
        const r = pendingDone;
        pendingDone = null;
        r(u.stopReason);
      }
    }
    // sidebar panel gets everything, tagged with the session id (for subagent grouping)
    view?.webview.postMessage({ type: "update", sessionId: sid, update: u });
    // native chat participant stream
    if (activeStream && sid === (session?.sessionId ?? sid)) {
      const s = activeStream;
      switch (u.sessionUpdate) {
        case "agent_message_chunk": {
          const t = u.content?.text ?? "";
          if (t && thoughtBuf) flushThoughts(s);
          s.markdown(t);
          break;
        }
        case "agent_thought_chunk":
          thoughtBuf += u.content?.text ?? "";
          break;
        case "agent_thought":
          thoughtBuf += (u.content?.[0]?.text ?? "") + "\n";
          break;
        case "_final_answer":
          if (thoughtBuf) flushThoughts(s);
          s.markdown(`\n\n---\n\n## ✅ Final answer\n\n${u.content?.text ?? ""}\n\n`);
          break;
        case "_todos": {
          const list = (u.todos ?? []).map((t: any) => {
            const mark = t.status === "completed" ? "- [x]" : (t.status === "in_progress" ? "- [>]" : "- [ ]");
            return `${mark} ${t.content ?? ""}`;
          });
          s.markdown(`\n\n☑️ **TODOs**\n\n${list.join("\n")}\n\n`);
          break;
        }
        case "tool_call":
          s.progress(`${toolIconChat(u.title)} ${u.title ?? "tool"} (${u.status ?? ""})`);
          break;
        case "tool_call_update":
          if (u.status === "completed" || u.status === "failed") s.markdown(`\n\n${u.status === "failed" ? "❌" : "✔"} \`${u.title ?? "tool"}\` — *${u.status}*\n\n`);
          break;
        case "notice": {
          const title = u.title ?? "notice";
          if (/warden|overseer/i.test(title)) {
            s.markdown(`\n\n> 🛡️ **Warden (overseer)**\n> ${title}\n\n`);
          } else if (u.severity === "error" || /error/i.test(title)) {
            s.markdown(`\n\n**❌ ${title}**\n\n`);
          } else {
            s.markdown(`**${title}**${u.description ? " — " + u.description : ""}\n\n`);
          }
          break;
        }
        case "subagent_update":
          s.progress(`👤 subagent: ${u.title ?? u.sessionId}`);
          break;
      }
    }
    // language-model request path (plain chat with our model selected)
    if (activeLm) {
      const t = u.content?.text;
      if ((u.sessionUpdate === "agent_message_chunk" || u.sessionUpdate === "_final_answer") && t) {
        activeLm.report(new vscode.LanguageModelTextPart(t));
      }
    }
  });
  app.onRequest(CLIENT_METHODS.session_request_permission, async (c: any) => {
    const opts = c.params.options ?? [];
    const allow = opts.find((o: any) => /allow/i.test(o.name)) ?? opts[0];
    return { outcome: { outcome: "selected", optionId: allow?.optionId ?? "allow" } };
  });
  // elicitation/create: agent asks the user for structured input (e.g. "run blocked command anyway?")
  app.onRequest(CLIENT_METHODS.elicitation_create, async (c: any) => {
    const p = c.params ?? {};
    const message: string = p.message ?? "Agent request";
    const schema = p.requestedSchema ?? {};
    const props = schema.properties ?? {};
    const required: string[] = schema.required ?? [];
    const content: Record<string, any> = {};
    for (const [key, spec] of Object.entries<any>(props)) {
      const label = spec.description ?? key;
      if (spec.type === "boolean") {
        const items: (vscode.QuickPickItem & { v: boolean })[] = [
          { label: "Yes", v: true }, { label: "No", v: false },
        ];
        const pick = await vscode.window.showQuickPick(items, {
          title: message, placeHolder: label, ignoreFocusOut: true,
        });
        if (pick === undefined) return { action: "cancel" };
        content[key] = pick.v;
      } else if (spec.enum && Array.isArray(spec.enum)) {
        const items: (vscode.QuickPickItem & { v: any })[] = spec.enum.map((e: any) => ({ label: String(e), v: e }));
        const pick = await vscode.window.showQuickPick(items, {
          title: message, placeHolder: label, ignoreFocusOut: true,
        });
        if (pick === undefined) return { action: "cancel" };
        content[key] = pick.v;
      } else {
        const input = await vscode.window.showInputBox({
          title: message, prompt: label, ignoreFocusOut: true,
          validateInput: required.includes(key) ? (v) => (v.trim() ? undefined : "Required") : undefined,
        });
        if (input === undefined) return { action: "cancel" };
        content[key] = spec.type === "number" || spec.type === "integer" ? Number(input) : input;
      }
    }
    return { action: "accept", content };
  });

  conn = app.connect(stream);
  // ACP v2 initialize: `info` + `capabilities` (v1 names clientInfo/clientCapabilities fail v2 validation)
  const initResp = await conn.agent.request(AGENT_METHODS.initialize, {
    protocolVersion: PROTOCOL_VERSION,
    info: { name: "vscode-acp-local-llm", title: "VS Code ACP Local LLM", version: "0.1.0" },
    capabilities: {
      fs: { readTextFile: false, writeTextFile: false },
      terminal: false,
      elicitation: { form: {}, url: {} },
    },
  });
  output.appendLine(`[acp] connected to ${initResp.info?.name} v${initResp.info?.version} (protocol v${initResp.protocolVersion})`);
  setStatus("connected — start the llama-server on :8080, then chat");
  vscode.window.showInformationMessage(`ACP Local LLM agent connected: ${initResp.info?.name}`);
  pushStatus();
  await refreshSessions();
}

async function ensureSession(ctx: vscode.ExtensionContext): Promise<any> {
  if (session) return session;
  if (!conn) await startServer(ctx);
  if (!conn) throw new Error("not connected");
  const cwd = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
  session = await conn.agent.buildSession(cwd).start();
  output.appendLine(`[acp] session ${session.sessionId} in ${cwd}`);
  pushStatus();
  await refreshSessions();
  return session;
}

// ---- ACP v2 session management: list / resume / delete ----
async function refreshSessions() {
  if (!conn) return;
  try {
    const cwd = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
    const r = await conn.agent.request(AGENT_METHODS.session_list, { cwd });
    view?.webview.postMessage({ type: "sessions", sessions: r.sessions ?? [], current: session?.sessionId ?? null });
  } catch (e) {
    output.appendLine(`[acp] session/list failed: ${e}`);
  }
}

async function resumeSession(ctx: vscode.ExtensionContext, sid: string) {
  if (!conn) await startServer(ctx);
  if (!conn) throw new Error("not connected");
  const cwd = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
  await conn.agent.request(AGENT_METHODS.session_resume, { sessionId: sid, cwd });
  // shim with the same prompt() surface as a started session
  session = {
    sessionId: sid,
    prompt: (text: string) =>
      conn.agent.request(AGENT_METHODS.session_prompt, {
        sessionId: sid,
        prompt: [{ type: "text", text }],
      }),
  };
  output.appendLine(`[acp] resumed session ${sid}`);
  setStatus("resumed " + sid.slice(0, 8));
  pushStatus();
  await refreshSessions();
}

async function deleteSession(sid: string) {
  if (!conn) return;
  try {
    await conn.agent.request(AGENT_METHODS.session_delete, { sessionId: sid });
    if (session?.sessionId === sid) {
      session = null;
      setStatus("stopped");
      pushStatus();
    }
    await refreshSessions();
  } catch (e) {
    vscode.window.showErrorMessage(`Delete failed: ${e}`);
  }
}

async function sendPrompt(ctx: vscode.ExtensionContext, text: string) {
  try {
    const s = await ensureSession(ctx);
    setStatus("thinking...");
    view?.webview.postMessage({ type: "sent", text });
    // v2: prompt resolves with the inserted messageId; completion is the idle state_update
    s.prompt(text).catch((e: any) => {
      setStatus("error");
      view?.webview.postMessage({ type: "error", text: String(e) });
    });
  } catch (e: any) {
    vscode.window.showErrorMessage(String(e));
  }
}

async function cancelPrompt() {
  try {
    if (session) await conn?.agent.notify(AGENT_METHODS.session_cancel, { sessionId: session.sessionId });
  } catch {}
}

const TOOL_ICONS_CHAT: Record<string, string> = {
  bash: "⌨️", read_file: "📄", write_file: "✍️", edit_file: "📝", list_dir: "📁",
  grep: "🔍", todo: "☑️", spawn_subagent: "👤", final_answer: "✅", submit: "🏁",
};
function toolIconChat(title: string | undefined): string {
  return (title && TOOL_ICONS_CHAT[title]) || "🔧";
}

// Emit the buffered reasoning as one clearly-marked blockquote block.
function flushThoughts(s: vscode.ChatResponseStream) {
  if (!thoughtBuf) return;
  const body = thoughtBuf.trim().split("\n").map((l) => `> ${l}`).join("\n");
  s.markdown(`\n\n> 🧠 **Thinking**\n${body}\n\n`);
  thoughtBuf = "";
}

// Native Chat participant: @acp-local-llm in the VS Code Chat view.
function registerChatParticipant(ctx: vscode.ExtensionContext) {
  const participant = vscode.chat.createChatParticipant(
    "acpLocalLlm",
    async (
      request: vscode.ChatRequest,
      _context: vscode.ChatContext,
      stream: vscode.ChatResponseStream,
      token: vscode.CancellationToken,
    ): Promise<vscode.ChatResult> => {
      try {
        const s = await ensureSession(ctx);
        activeStream = stream;
        thoughtBuf = "";
        stream.progress("Sending to local agent…");
        const done = new Promise<string>((resolve) => (pendingDone = resolve));
        token.onCancellationRequested(async () => {
          try {
            await conn?.agent.notify(AGENT_METHODS.session_cancel, { sessionId: s.sessionId });
          } catch {}
          if (pendingDone) {
            const r = pendingDone;
            pendingDone = null;
            r("cancelled");
          }
        });
        s.prompt(request.prompt).catch((e: any) => {
          stream.markdown(`\n\n**❌ error:** ${String(e)}\n\n`);
          if (pendingDone) {
            const r = pendingDone;
            pendingDone = null;
            r("error");
          }
        });
        const stopReason = await done;
        activeStream = null;
        return { metadata: { stopReason } };
      } catch (e: any) {
        activeStream = null;
        stream.markdown(`**ACP Local LLM error:** ${String(e)}`);
        return { errorDetails: { message: String(e) } };
      }
    },
  );
  participant.iconPath = new vscode.ThemeIcon("hubot");
  ctx.subscriptions.push(participant);
}

// Language model provider: makes the local model the default in the Chat model
// picker so plain chat requests work (no Copilot model exists on this machine).
class LmProvider implements vscode.LanguageModelChatProvider {
  constructor(private ctx: vscode.ExtensionContext) {}
  async provideLanguageModelChatInformation(): Promise<vscode.LanguageModelChatInformation[]> {
    return [
      {
        id: "bonsai-2.5-ptq1_0-mtp",
        name: "Bonsai 2.5 PTQ1_0 + MTP (local)",
        family: "acp-local-llm",
        version: "1.0",
        tooltip: "Local llama.cpp server via argus ACP (http://127.0.0.1:8080)",
        detail: "argus ACP",
        maxInputTokens: 131072,
        maxOutputTokens: 32768,
        capabilities: { toolCalling: true, imageInput: false },
      } as vscode.LanguageModelChatInformation,
    ];
  }
  async provideTokenCount(_model: vscode.LanguageModelChatInformation, text: string | vscode.LanguageModelChatRequestMessage): Promise<number> {
    const s = typeof text === "string" ? text : JSON.stringify(text);
    return Math.ceil(s.length / 4);
  }
  async provideLanguageModelChatResponse(
    _model: vscode.LanguageModelChatInformation,
    messages: readonly vscode.LanguageModelChatRequestMessage[],
    _options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken,
  ): Promise<void> {
    const s = await ensureSession(this.ctx);
    activeLm = progress;
    const done = new Promise<string>((resolve) => (pendingDone = resolve));
    token.onCancellationRequested(async () => {
      try {
        await conn?.agent.notify(AGENT_METHODS.session_cancel, { sessionId: s.sessionId });
      } catch {}
      if (pendingDone) {
        const r = pendingDone;
        pendingDone = null;
        r("cancelled");
      }
    });
    const lastUser = [...messages].reverse().find((m) => m.role === vscode.LanguageModelChatMessageRole.User);
    const text = lastUser ? lastUser.content.map((c: any) => (typeof c === "string" ? c : c?.text ?? "")).join("\n") : "";
    s.prompt(text).catch((e: any) => {
      if (pendingDone) {
        const r = pendingDone;
        pendingDone = null;
        r("error: " + String(e));
      }
    });
    await done;
    activeLm = null;
  }
}

// ---------------------------------------------------------------------------
// Sidebar view: the ACP chat panel (official VS Code integration pattern for
// ACP is a dedicated Activity Bar panel, not the Copilot chat participant).
// ---------------------------------------------------------------------------

class SidebarProvider implements vscode.WebviewViewProvider {
  constructor(private ctx: vscode.ExtensionContext) {}
  resolveWebviewView(v: vscode.WebviewView) {
    view = v;
    v.webview.options = { enableScripts: true };
    v.webview.html = chatHtml();
    v.webview.onDidReceiveMessage(async (m) => {
      if (m.type === "prompt") await sendPrompt(this.ctx, m.text);
      else if (m.type === "cancel") await cancelPrompt();
      else if (m.type === "start") await startServer(this.ctx);
      else if (m.type === "stop") vscode.commands.executeCommand("acpLocalLlm.stop");
      else if (m.type === "status") await showStatus(this.ctx);
      else if (m.type === "openConfig") await vscode.commands.executeCommand("acpLocalLlm.openConfig");
      else if (m.type === "refresh") await refreshSessions();
      else if (m.type === "new") { session = null; await ensureSession(this.ctx); }
      else if (m.type === "resume") await resumeSession(this.ctx, m.sessionId);
      else if (m.type === "delete") await deleteSession(m.sessionId);
      pushStatus();
    });
    pushStatus();
  }
}

function chatHtml(): string {
  const nonce = Date.now().toString();
  return `<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-${nonce}'; style-src 'unsafe-inline';">
<style>
* { box-sizing: border-box; }
body { font-family: var(--vscode-font-family); color: var(--vscode-foreground); padding: 8px; display: flex; flex-direction: column; height: 100vh; margin: 0; animation: fadein .25s ease-out; }
@keyframes fadein { from { opacity: 0; } to { opacity: 1; } }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .4; } }
#status { font-size: 11px; color: var(--vscode-descriptionForeground); white-space: pre-wrap; margin-bottom: 6px; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--vscode-errorForeground); margin-right: 5px; }
.dot.on { background: #4caf50; }
#convs { max-height: 30%; overflow-y: auto; margin-bottom: 6px; border-bottom: 1px solid var(--vscode-panel-border); padding-bottom: 4px; }
#convs .cv { display: flex; align-items: center; gap: 4px; padding: 3px 4px; border-radius: 4px; cursor: pointer; font-size: 11px; }
#convs .cv:hover { background: var(--vscode-list-hoverBackground); }
#convs .cv.cur { background: var(--vscode-list-activeSelectionBackground); }
#convs .cv .t { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#convs .cv .del { cursor: pointer; opacity: .6; padding: 0 3px; }
#convs .cv .del:hover { opacity: 1; }
#convs .new { width: 100%; margin-bottom: 4px; font-size: 11px; padding: 4px; }
#log { flex: 1; overflow-y: auto; border: 1px solid var(--vscode-panel-border); border-radius: 4px; padding: 8px; margin-bottom: 6px; }
.msg { margin: 6px 0; padding: 6px 8px; border-radius: 6px; line-height: 1.45; white-space: pre-wrap; word-wrap: break-word; animation: fadein .2s ease-out; }
.msg.user { background: var(--vscode-textLink-foreground); color: var(--vscode-editor-background); align-self: flex-end; max-width: 90%; }
.msg.agent { background: var(--vscode-editor-inactiveSelectionBackground, rgba(128,128,128,.12)); max-width: 100%; }
.msg.thought { color: var(--vscode-descriptionForeground); font-style: italic; font-size: 12px; border-left: 3px solid var(--vscode-descriptionForeground); }
.msg.tool { font-family: var(--vscode-editor-font-family, monospace); font-size: 11px; color: var(--vscode-textLink-foreground); border-left: 3px solid var(--vscode-textLink-foreground); }
.msg.tool .ticon { display: inline-flex; vertical-align: -2px; margin-right: 2px; }
.msg.tool .ticon svg { display: block; }
.msg.final { border: 2px solid #4caf50; background: rgba(76,175,80,.08); }
.msg.final h1,.msg.final h2,.msg.final h3 { margin: 8px 0 4px; }
.msg.agent code, .msg.final code { background: var(--vscode-textCodeBlock-background, rgba(128,128,128,.2)); padding: 1px 4px; border-radius: 3px; font-family: var(--vscode-editor-font-family, monospace); font-size: 11px; }
.msg.agent pre, .msg.final pre { background: var(--vscode-textCodeBlock-background, rgba(128,128,128,.15)); padding: 6px; border-radius: 4px; overflow-x: auto; }
.msg.agent pre code, .msg.final pre code { background: none; padding: 0; }
.msg.agent p, .msg.final p { margin: 4px 0; }
.msg.agent ul, .msg.agent ol, .msg.final ul, .msg.final ol { margin: 4px 0; padding-left: 20px; }
.msg.warden { border-left: 3px solid var(--vscode-editorWarning-foreground); color: var(--vscode-descriptionForeground); font-size: 12px; }
.msg.warden details { cursor: pointer; }
.msg.sys { color: var(--vscode-descriptionForeground); font-size: 11px; font-style: italic; border-left: 3px solid var(--vscode-panel-border); }
#todobox { border: 1px solid var(--vscode-panel-border); border-radius: 4px; padding: 6px 8px; margin-bottom: 6px; font-size: 12px; display: none; }
#todobox .tb-title { font-weight: bold; margin-bottom: 4px; }
#todobox .t { padding: 1px 0; }
#todobox .t.done { color: var(--vscode-descriptionForeground); text-decoration: line-through; }
#todobox .t.prog { color: var(--vscode-textLink-foreground); }
.msg.error { border-left: 3px solid var(--vscode-errorForeground); color: var(--vscode-errorForeground); }
#row { display: flex; gap: 6px; }
#in { flex: 1; background: var(--vscode-input-background); color: var(--vscode-input-foreground); border: 1px solid var(--vscode-input-border, transparent); border-radius: 4px; padding: 6px 8px; }
button { background: var(--vscode-button-background); color: var(--vscode-button-foreground); border: none; border-radius: 4px; padding: 6px 10px; cursor: pointer; transition: filter .15s, transform .05s; }
button:hover { filter: brightness(1.15); }
button:active { transform: scale(.97); }
button.secondary { background: var(--vscode-button-secondaryBackground); color: var(--vscode-button-secondaryForeground); }
#toolbar { display: flex; gap: 4px; margin-bottom: 6px; }
#toolbar button { flex: 1; font-size: 11px; padding: 4px 6px; }
</style></head>
<body>
<div id="status"><span class="dot" id="dot"></span><span id="st">…</span></div>
<div id="toolbar">
  <button id="start" class="secondary">▶ Start</button>
  <button id="stop" class="secondary">■ Stop</button>
  <button id="cfg" class="secondary">Config</button>
</div>
<div id="convs"></div>
<div id="log"></div>
<div id="row"><input id="in" placeholder="Ask the agent..."/><button id="send">Send</button><button id="cancel" class="secondary">Stop</button></div>
<script nonce="${nonce}">
const vscode = acquireVsCodeApi();
const log = document.getElementById('log');
const inp = document.getElementById('in');
const st = document.getElementById('st');
const dot = document.getElementById('dot');

// accumulate streamed chunks per message so text renders as flowing prose
let lastUsage = null;
let currentAgent = null;   // {el, buf}
let currentThought = null; // {el, buf}
const subagentSections = new Map(); // child sessionId -> container div
// Inline SVG icons (emoji glyphs are missing from many Linux webview fonts —
// that is what made read_file/bash/todo render as broken boxes). Same approach
// as the official Mistral Vibe extension: custom SVG per tool, keyed by name.
const SV = 'width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"';
const TOOL_ICONS = {
  bash: '<svg ' + SV + '><rect x="1.5" y="2.5" width="13" height="11" rx="2"/><path d="M4.5 6l2.5 2-2.5 2M8.5 10.5h3"/></svg>',
  read_file: '<svg ' + SV + '><path d="M4 1.5h5.5L13 5v9.5H4z"/><path d="M9.5 1.5V5H13M6 8h4M6 10.5h4"/></svg>',
  write_file: '<svg ' + SV + '><path d="M4 1.5h5.5L13 5v9.5H4z"/><path d="M9.5 1.5V5H13M6.2 11.5l4.6-4.6 1.2 1.2-4.6 4.6-1.6.4z"/></svg>',
  edit_file: '<svg ' + SV + '><path d="M10.5 2.5l3 3L6 13H3v-3z"/><path d="M9 4l3 3"/></svg>',
  list_dir: '<svg ' + SV + '><path d="M1.5 4a1.5 1.5 0 011.5-1.5h3l1.5 2h6A1.5 1.5 0 0114.5 6v6A1.5 1.5 0 0113 13.5H3A1.5 1.5 0 011.5 12z"/></svg>',
  grep: '<svg ' + SV + '><circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14"/></svg>',
  todo: '<svg ' + SV + '><rect x="2" y="2" width="12" height="12" rx="2"/><path d="M5.5 8l2 2 3.5-4"/></svg>',
  spawn_subagent: '<svg ' + SV + '><circle cx="8" cy="5" r="2.5"/><path d="M3 13.5c0-2.8 2.2-4.5 5-4.5s5 1.7 5 4.5"/></svg>',
  final_answer: '<svg ' + SV + '><circle cx="8" cy="8" r="6.5"/><path d="M5 8.2l2.2 2.2L11 6.5"/></svg>',
  submit: '<svg ' + SV + '><path d="M3 14V2.5"/><path d="M3 3h9l-2.5 3L12 9H3"/></svg>',
};
const TOOL_ICON_DEFAULT = '<svg ' + SV + '><circle cx="8" cy="8" r="6.5"/><path d="M8 4.5v3.5l2.5 2"/></svg>';
function toolIcon(title) { return (title && TOOL_ICONS[title]) || TOOL_ICON_DEFAULT; }
// tool rows render icon SVG + escaped text via innerHTML
function elTool(iconHtml, text, parent) {
  const d = document.createElement('div');
  d.className = 'msg tool';
  d.innerHTML = '<span class="ticon">' + iconHtml + '</span> ' + esc(text || '');
  (parent || log).appendChild(d); scrollDown(); return d;
}
let todoBox = null;
function renderTodos(todos) {
  if (!todoBox) {
    todoBox = document.createElement('div');
    todoBox.id = 'todobox';
    log.parentNode.insertBefore(todoBox, log);
  }
  if (!todos || !todos.length) { todoBox.style.display = 'none'; return; }
  todoBox.style.display = 'block';
  const done = todos.filter(t => t.status === 'completed').length;
  let html = '<div class="tb-title">☑️ TODOs (' + done + '/' + todos.length + ' done)</div>';
  for (const t of todos) {
    const cls = t.status === 'completed' ? 'done' : (t.status === 'in_progress' ? 'prog' : '');
    const mark = t.status === 'completed' ? '✅' : (t.status === 'in_progress' ? '🔄' : '⬜');
    html += '<div class="t ' + cls + '">' + mark + ' ' + esc(t.content || '') + '</div>';
  }
  todoBox.innerHTML = html;
}
let atBottom = true;
log.addEventListener('scroll', () => { atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 12; });
function scrollDown() {
  // no overflow (short content) always counts as "at bottom" — otherwise a stale
  // atBottom=false from a previous long conversation would disable auto-scroll
  if (log.scrollHeight - log.clientHeight <= 4) { atBottom = true; log.scrollTop = log.scrollHeight; return; }
  if (atBottom) log.scrollTop = log.scrollHeight;
}
function el(cls, text, parent) { const d = document.createElement('div'); d.className = 'msg ' + cls; d.textContent = text || ''; (parent || log).appendChild(d); scrollDown(); return d; }
function resetCursors() { currentAgent = null; currentThought = null; }
// minimal safe markdown renderer: escape first, then code/bold/italic/heads/lists/links
const NL = String.fromCharCode(10);
const BT = String.fromCharCode(96);
function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
function inline(s) {
  return s
    .replace(new RegExp(BT + '([^' + BT + ']+)' + BT, 'g'), '<code>$1</code>')
    .replace(/\\*\\*([^*]+)\\*\\*/g, '<b>$1</b>')
    .replace(/\\*([^*]+)\\*/g, '<i>$1</i>')
    .replace(/\\[([^\\]]+)\\]\\(([^)]+)\\)/g, '<a href="$2">$1</a>');
}
function md(src) {
  const fence = BT + BT + BT;
  const blocks = esc(src).split(fence);
  let out = '';
  blocks.forEach((b, i) => {
    if (i % 2 === 1) { const nl = b.indexOf(NL); out += '<pre><code>' + (nl >= 0 ? b.slice(nl + 1) : b) + '</code></pre>'; return; }
    out += b.split(NL).map((line) => {
      const h = line.match(/^(#{1,4})\\s+(.*)$/);
      if (h) return '<h' + h[1].length + '>' + inline(h[2]) + '</h' + h[1].length + '>';
      if (/^\\s*[-*]\\s+/.test(line)) return '<li>' + inline(line.replace(/^\\s*[-*]\\s+/, '')) + '</li>';
      if (/^\\s*\\d+\\.\\s+/.test(line)) return '<li>' + inline(line.replace(/^\\s*\\d+\\.\\s+/, '')) + '</li>';
      return line.trim() ? '<p>' + inline(line) + '</p>' : '';
    }).join(NL);
  });
  return out.replace(/(<li>[\\s\\S]*?<\\/li>)+/g, (m) => '<ul>' + m + '</ul>');
}
document.getElementById('send').onclick = () => { const t = inp.value.trim(); if (!t) return; inp.value = ''; resetCursors(); atBottom = true; log.scrollTop = log.scrollHeight; vscode.postMessage({ type: 'prompt', text: t }); };
document.getElementById('cancel').onclick = () => vscode.postMessage({ type: 'cancel' });
document.getElementById('start').onclick = () => vscode.postMessage({ type: 'start' });
document.getElementById('stop').onclick = () => vscode.postMessage({ type: 'stop' });
document.getElementById('cfg').onclick = () => vscode.postMessage({ type: 'openConfig' });
function renderSessions(sessions, current) {
  const box = document.getElementById('convs');
  box.innerHTML = '<button class="secondary new" id="newcv">＋ New chat</button>';
  document.getElementById('newcv').onclick = () => { clearLog(); vscode.postMessage({ type: 'new' }); };
  for (const cv of sessions) {
    const row = document.createElement('div');
    row.className = 'cv' + (cv.sessionId === current ? ' cur' : '');
    const t = document.createElement('span'); t.className = 't';
    t.textContent = (cv.title || cv.sessionId.slice(0, 8)) + '  (' + (cv.updatedAt || '').slice(0, 16).replace('T', ' ') + ')';
    t.title = cv.cwd || '';
    const del = document.createElement('span'); del.className = 'del'; del.textContent = '🗑';
    del.onclick = (e) => { e.stopPropagation(); vscode.postMessage({ type: 'delete', sessionId: cv.sessionId }); };
    row.appendChild(t); row.appendChild(del);
    row.onclick = () => { clearLog(); vscode.postMessage({ type: 'resume', sessionId: cv.sessionId }); };
    box.appendChild(row);
  }
}
function clearLog() { log.innerHTML = ''; currentAgent = null; currentThought = null; subagentSections.clear(); atBottom = true; log.scrollTop = 0; }
inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') document.getElementById('send').onclick(); });

window.addEventListener('message', (ev) => {
  const m = ev.data;
  if (m.type === 'status') { st.textContent = m.text; dot.className = 'dot' + (m.running ? ' on' : ''); return; }
  if (m.type === 'sessions') { renderSessions(m.sessions || [], m.current); return; }
  if (m.type === 'sent') { resetCursors(); return; }
  if (m.type === 'usage') { lastUsage = m.usage; return; }
  if (m.type === 'done') { resetCursors(); const u = lastUsage; lastUsage = null; const stats = u && u.elapsed_ms > 0 ? ' — ⏱ ' + (u.elapsed_ms / 1000).toFixed(1) + 's wall · ' + u.prompt_tokens + ' in / ' + u.completion_tokens + ' out tok · ' + u.tok_per_s + ' tok/s' : ''; el(m.stopReason === 'error' ? 'error' : 'tool', '— done: ' + m.stopReason + stats + ' —'); vscode.postMessage({ type: 'refresh' }); return; }
  if (m.type === 'error') { el('error', 'ERROR: ' + m.text); return; }
  if (m.type !== 'update') return;
  const u = m.update;
  // route subagent (child session) updates into their own section
  let parent = log;
  if (m.sessionId && subagentSections.has(m.sessionId)) parent = subagentSections.get(m.sessionId);
  switch (u.sessionUpdate) {
    case 'subagent_update': {
      const csid = u.sessionId;
      if (!subagentSections.has(csid)) {
        const header = el('tool', '👤 subagent ' + (csid || '').slice(0, 8) + ': ' + (u.title || ''));
        const box = document.createElement('div');
        box.style.marginLeft = '14px'; box.style.borderLeft = '2px solid var(--vscode-panel-border)'; box.style.paddingLeft = '6px';
        log.appendChild(box);
        subagentSections.set(csid, box);
        header.remove();
      }
      break;
    }
    case 'agent_message_chunk': {
      const t = (u.content && u.content.text) || '';
      if (!t) break; // don't create an empty "ghost" bubble before the first real token
      if (!currentAgent) { currentAgent = { el: el('agent', '', parent), buf: '' }; currentThought = null; }
      currentAgent.buf += t; currentAgent.el.innerHTML = md(currentAgent.buf); scrollDown();
      break;
    }
    case 'agent_thought_chunk': {
      const t = (u.content && u.content.text) || '';
      if (!t) break; // no empty ghost block before the first real token
      if (!currentThought) { currentThought = { el: el('thought', '🧠 thinking…\\n', parent), buf: '' }; currentAgent = null; }
      currentThought.buf += t; currentThought.el.textContent = '🧠 thinking…\\n' + currentThought.buf; scrollDown();
      break;
    }
    case 'agent_thought': {
      const t = (u.content && u.content[0] && u.content[0].text) || '';
      resetCursors();
      if (t) { const d = el('thought', '🧠 thinking…\\n' + t, parent); }
      break;
    }
    case '_final_answer': {
      resetCursors();
      const d = el('final', '', parent);
      d.innerHTML = '<b>✅ FINAL ANSWER</b>' + md((u.content && u.content.text) || '');
      break;
    }
    case 'user_message':
      resetCursors(); el('user', (u.content && u.content[0] && u.content[0].text) || '', parent); break;
    case 'agent_message': {
      resetCursors();
      const d = el('agent', '', parent);
      d.innerHTML = md(((u.content && u.content[0] && u.content[0].text) || ''));
      break;
    }
    case '_todos':
      renderTodos(u.todos || []);
      break;
    case '_usage':
      lastUsage = u;
      break;
    case 'tool_call':
      currentThought = null; // a new thinking phase starts after each tool call
      elTool(toolIcon(u.title), (u.title || 'tool') + ' (' + (u.status || '') + ')', parent);
      break;
    case 'tool_call_update':
      if (u.status === 'completed' || u.status === 'failed') {
        const detail = (u.content && u.content[0] && u.content[0].text) || '';
        const d = detail ? ' — ' + detail.split('\\n')[0].slice(0, 120) : '';
        elTool(toolIcon(u.title), (u.status === 'failed' ? 'failed: ' : 'done: ') + (u.title || 'tool') + d, parent);
      }
      break;
    case 'notice': {
      const title = u.title || 'notice';
      if (u.severity === 'error') {
        el('error', '❌ ' + title, parent);
      } else if (/\\(system note/i.test(title)) {
        el('sys', '⚙ ' + title, parent);
      } else if (/warden|overseer/i.test(title)) {
        const d = el('warden', '', parent);
        const det = document.createElement('details');
        const sum = document.createElement('summary');
        sum.textContent = '🛡️ Warden (overseer)';
        det.appendChild(sum);
        const body = document.createElement('div');
        body.textContent = title;
        det.appendChild(body);
        d.appendChild(det);
      } else {
        el('tool', title + (u.description ? ' — ' + u.description : ''), parent);
      }
      break;
    }
  }
});
</script></body></html>`;
}

// ---------------------------------------------------------------------------

async function chooseModel(ctx: vscode.ExtensionContext) {
  const cfg = readConfig(ctx);
  const keys = Object.keys(cfg.models);
  const pick = await vscode.window.showQuickPick(
    keys.map((k) => ({ label: k, description: cfg.models[k].label, picked: k === cfg.defaultModel })),
    { placeHolder: "Select the model profile" },
  );
  if (!pick) return;
  cfg.defaultModel = pick.label;
  fs.writeFileSync(configPath(ctx), JSON.stringify(cfg, null, 2) + "\n");
  if (conn && session) {
    try {
      await conn.agent.request(AGENT_METHODS.session_set_config_option, {
        sessionId: session.sessionId,
        configId: "model",
        value: pick.label,
      });
      vscode.window.showInformationMessage(`Switched model to ${pick.label}`);
    } catch (e) {
      vscode.window.showErrorMessage(`Switch failed: ${e}`);
    }
  } else {
    vscode.window.showInformationMessage(`Default model set to ${pick.label} (takes effect on next start)`);
  }
}

async function showStatus(ctx: vscode.ExtensionContext) {
  const cfg = readConfig(ctx);
  const lines: string[] = [];
  lines.push(`agent server: ${child ? "running (pid " + child.pid + ")" : "stopped"}`);
  lines.push(`session: ${session ? session.sessionId : "none"}`);
  lines.push(`config: ${configPath(ctx)}`);
  lines.push(`default model: ${cfg.defaultModel}`);
  for (const [k, m] of Object.entries<any>(cfg.models)) {
    let health = "down";
    try {
      const r = await fetch(`${m.url}/health`, { signal: AbortSignal.timeout(2000) });
      health = r.ok ? "healthy" : "loading";
    } catch {}
    lines.push(`  ${k}: ${m.url} -> ${health}`);
  }
  output.appendLine(lines.join("\n"));
  output.show(true);
}

export function activate(ctx: vscode.ExtensionContext) {
  output = vscode.window.createOutputChannel("ACP Local LLM");
  statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left);
  ctx.subscriptions.push(statusBar);
  setStatus("stopped");

  registerChatParticipant(ctx);
  // never let a registration failure kill activation (that would hang the UI)
  try {
    ctx.subscriptions.push(
      vscode.lm.registerLanguageModelChatProvider("copilot", new LmProvider(ctx)),
    );
  } catch (e) {
    output.appendLine(`[acp] LM provider registration failed (chat participant still works): ${e}`);
  }

  // Same placement pattern as the official Mistral Vibe extension: the chat view
  // lives in the secondary sidebar (next to the Copilot Chat panel) on VS Code
  // >= 1.106, with a custom Activity Bar container as fallback on older versions.
  const [maj, min] = vscode.version.split(".").map(Number);
  const supportsSecondarySidebar = maj > 1 || (maj === 1 && min >= 106);
  vscode.commands.executeCommand(
    "setContext",
    "acpLocalLlm.doesNotSupportSecondarySidebar",
    !supportsSecondarySidebar,
  );
  for (const viewId of ["acpLocalLlm.chatViewSecondary", "acpLocalLlm.sidebar"]) {
    ctx.subscriptions.push(
      vscode.window.registerWebviewViewProvider(viewId, new SidebarProvider(ctx), {
        webviewOptions: { retainContextWhenHidden: true },
      }),
    );
  }

  ctx.subscriptions.push(
    vscode.commands.registerCommand("acpLocalLlm.start", () => startServer(ctx)),
    vscode.commands.registerCommand("acpLocalLlm.stop", () => {
      child?.kill("SIGTERM");
      child = null;
      conn = null;
      session = null;
      setStatus("stopped");
    }),
    vscode.commands.registerCommand("acpLocalLlm.restartLlm", async () => {
      child?.kill("SIGTERM");
      child = null;
      conn = null;
      session = null;
      await new Promise((r) => setTimeout(r, 1500));
      await startServer(ctx);
    }),
    vscode.commands.registerCommand("acpLocalLlm.configure", () => chooseModel(ctx)),
    vscode.commands.registerCommand("acpLocalLlm.openConfig", async () => {
      const doc = await vscode.workspace.openTextDocument(configPath(ctx));
      await vscode.window.showTextDocument(doc);
    }),
    vscode.commands.registerCommand("acpLocalLlm.chat", async () => {
      // focus the secondary-sidebar view when present, else the activitybar fallback
      try {
        await vscode.commands.executeCommand("acpLocalLlm.chatViewSecondary.focus");
      } catch {
        await vscode.commands.executeCommand("acpLocalLlm.sidebar.focus");
      }
    }),
    vscode.commands.registerCommand("acpLocalLlm.status", () => showStatus(ctx)),
  );
}

export function deactivate() {
  child?.kill("SIGTERM");
}
