use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub chat_template_kwargs: Value,
    /// extra per-request sampling params passed through to llama-server as-is
    /// (repeat_penalty, frequency_penalty, dry_multiplier, dry_base, ...)
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

impl Sampling {
    pub fn to_body(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("temperature".into(), self.temperature.into());
        m.insert("top_p".into(), self.top_p.into());
        m.insert("top_k".into(), self.top_k.into());
        m.insert("min_p".into(), self.min_p.into());
        m.insert("presence_penalty".into(), self.presence_penalty.into());
        m.insert("chat_template_kwargs".into(), self.chat_template_kwargs.clone());
        for (k, v) in &self.extra {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

/// One model profile. argus has NO embedded llama.cpp backend and never spawns a
/// process: every profile must point at an already-running llama-server via `url`
/// (e.g. "http://127.0.0.1:8080"); argus only health-checks it and talks HTTP.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub label: String,
    /// base URL of a live llama-server's HTTP API (required)
    pub url: String,
    /// context size of that server, for compaction bookkeeping (set explicitly,
    /// e.g. 131072 for `-c 131072`)
    #[serde(rename = "ctxSize", default = "default_ctx_size")]
    pub ctx_size: u32,
    pub sampling: Sampling,
}

fn default_ctx_size() -> u32 {
    131072
}

impl ModelConfig {
    /// Base URL of the server's HTTP API.
    pub fn base_url(&self) -> String {
        self.url.trim_end_matches('/').to_string()
    }
    pub fn ctx_size(&self) -> u32 {
        self.ctx_size
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OverseerConfig {
    pub enabled: bool,
    #[serde(rename = "reviewEveryTurns", default = "default_review_every")]
    pub review_every_turns: u32,
    #[serde(rename = "maxReviewTokens", default = "default_max_review_tokens")]
    pub max_review_tokens: u32,
    /// HTTP timeout for a single warden review request, in seconds. A wedged or
    /// overloaded warden must never stall the agent loop longer than this.
    #[serde(rename = "reviewTimeoutSec", default = "default_review_timeout")]
    pub review_timeout_sec: u64,
    /// How long to wait for a standalone warden server to become healthy before
    /// giving up (the agent then runs without reviews instead of freezing).
    #[serde(rename = "spawnTimeoutSec", default = "default_spawn_timeout")]
    pub spawn_timeout_sec: u64,
    /// If true, every `bash` command is sent to the warden for preflight review
    /// before execution (BLOCK verdicts are not executed).
    #[serde(rename = "preflightCommands", default = "default_true")]
    pub preflight_commands: bool,
    #[serde(rename = "preflightMaxTokens", default = "default_preflight_tokens")]
    pub preflight_max_tokens: u32,
    #[serde(rename = "commandPrompt", default = "default_command_prompt")]
    pub command_prompt: String,
    #[serde(default = "default_warden_prompt")]
    pub prompt: String,
    /// Reuse this entry of `models` as the warden server: no second server is
    /// started, reviews go to the already-running server between turns.
    /// This is the safe default — two servers pinned to the same
    /// GPU (e.g. both on `-dev Vulkan0` of the 780M iGPU) exceed its heap, the
    /// device is lost and the whole machine stalls until reboot.
    #[serde(rename = "reuseModel")]
    pub reuse_model: Option<String>,
    /// Warden sampling; falls back to the resolved model's sampling.
    #[serde(default)]
    pub sampling: Option<Sampling>,
    /// Standalone warden server, only used when `reuseModel` is not set. Must be
    /// an external `url` server on a device the main model does not use.
    #[serde(default)]
    pub model: Option<ModelConfig>,
}

impl OverseerConfig {
    /// Resolve which server the warden talks to.
    pub fn resolve_model<'a>(&'a self, cfg: &'a AcpConfig) -> Result<&'a ModelConfig, String> {
        if let Some(key) = &self.reuse_model {
            cfg.models
                .get(key)
                .ok_or_else(|| format!("overseer reuseModel '{key}' is not in models"))
        } else if let Some(m) = &self.model {
            Ok(m)
        } else {
            Err("overseer config has neither reuseModel nor model".into())
        }
    }

    pub fn sampling_for(&self, resolved: &ModelConfig) -> Sampling {
        self.sampling.clone().unwrap_or_else(|| resolved.sampling.clone())
    }
}

fn default_review_every() -> u32 {
    3
}
fn default_max_review_tokens() -> u32 {
    512
}
fn default_review_timeout() -> u64 {
    120
}
fn default_spawn_timeout() -> u64 {
    120
}
fn default_true() -> bool {
    true
}
fn default_preflight_tokens() -> u32 {
    128
}
fn default_command_prompt() -> String {
    "You are a preflight safety reviewer for an autonomous coding agent running in a local sandbox. \
     The agent's workspace (cwd) is given below. Review the shell command before it executes. \
     Reply exactly OK if the command is safe and plausibly serves the current task (sudo is fine when it \
     plausibly serves the task, e.g. insmod for a kernel-module task). \
     Reply WARN: <one-line reason> if it is risky but arguably needed (writes outside the cwd, network access, package installs) — it will still run, but the agent gets warned. \
     Reply BLOCK: <one-line reason> ONLY for clearly dangerous or destructive commands: rm -rf outside the workspace, \
     writes to system paths (/etc, /usr, /lib, /boot, device nodes), dd/format to block devices, disabling security \
     or networking, fork bombs, credential/exfiltration attempts. One line total."
        .to_string()
}
fn default_warden_prompt() -> String {
    "You are the Warden, a reviewer overseeing an autonomous coding agent. You do NOT do the task yourself. \
     Read the recent transcript and check for: repeated identical tool calls with no progress, shell commands that \
     should have used the dedicated tools (read_file/grep/list_dir/write_file/edit_file instead of cat/ls/grep/find), \
     ignored errors or failing tests, edits to test/verifier files, premature submit, or going in circles. \
     Also check the agent's TODO LIST (shown in the system message / todo tool results): it must stay current — items \
     added when planning, marked in_progress while working on them, completed when done; flag a stale or ignored list. \
     Also check SUBAGENT usage (the spawn_subagent log below): subagents are for well-scoped independent subtasks only — \
     flag delegation that dodges the main task, subtasks that are too vague to succeed, or results that were accepted \
     without being checked against the actual files/output. \
     Reply with exactly OK if the agent is on track, otherwise reply with a short correction (max 3 sentences) \
     addressed to the agent, starting with CORRECTION:."
        .to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentLimits {
    #[serde(rename = "maxTurns")]
    pub max_turns: u32,
    #[serde(rename = "maxTokensPerTurn")]
    pub max_tokens_per_turn: u32,
    #[serde(rename = "bashTimeoutSec")]
    pub bash_timeout_sec: u64,
    #[serde(default)]
    pub compaction: Compaction,
}

/// Model-based context compaction. When the last request's prompt tokens exceed
/// atPercent% of the context window, the middle of the transcript is summarized
/// by the model itself. The original user task is always kept as its own message
/// and is never fed into the summarizer's output, so it cannot be duplicated or
/// misaligned inside the compaction note.
#[derive(Debug, Clone, Deserialize)]
pub struct Compaction {
    #[serde(rename = "atPercent", default = "default_compact_at")]
    pub at_percent: u32,
    #[serde(rename = "maxTokens", default = "default_compact_tokens")]
    pub max_tokens: u32,
    #[serde(rename = "keepTail", default = "default_compact_tail")]
    pub keep_tail: usize,
    #[serde(rename = "timeoutSec", default = "default_compact_timeout")]
    pub timeout_sec: u64,
}

impl Default for Compaction {
    fn default() -> Self {
        Compaction {
            at_percent: default_compact_at(),
            max_tokens: default_compact_tokens(),
            keep_tail: default_compact_tail(),
            timeout_sec: default_compact_timeout(),
        }
    }
}

fn default_compact_at() -> u32 {
    75
}
fn default_compact_tokens() -> u32 {
    1024
}
fn default_compact_tail() -> usize {
    8
}
fn default_compact_timeout() -> u64 {
    300
}

#[derive(Debug, Clone, Deserialize)]
pub struct AcpConfig {
    #[serde(rename = "defaultModel")]
    pub default_model: String,
    pub models: std::collections::HashMap<String, ModelConfig>,
    pub agent: AgentLimits,
    pub overseer: Option<OverseerConfig>,
}

pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("ACP_LLM_CONFIG") {
        return PathBuf::from(p);
    }
    // next to the executable, else cwd
    if let Ok(exe) = std::env::current_exe() {
        let p = exe.parent().unwrap().join("config.json");
        if p.exists() {
            return p;
        }
    }
    PathBuf::from("config.json")
}

pub fn load_config() -> AcpConfig {
    let path = config_path();
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read config {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("bad config {}: {e}", path.display()))
}
