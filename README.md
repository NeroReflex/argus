# bench — Bonsai 2.5 Q1_0 + MTP on iGPU, served to the ACP agent

Minimal setup: one model (`models/bonsai-PTQ1_0-mtp.gguf`), one llama.cpp binary
(PrismML fork, CUDA + Vulkan), one ACP server (`argus/`, Rust, talks to the live
llama-server over HTTP — no embedded backend, no spawned processes), one VS Code
extension (`acp/vscode-extension/`).

## 1. Build the llama.cpp fork (PrismML, CUDA + Vulkan)

The ternary PTQ1_0 quant + MTP draft head are only supported by the PrismML fork:

```bash
git clone https://github.com/prismml-eng/llama.cpp prism-src
cd prism-src
git checkout f702476   # tested commit

cmake -S . -B build-cuda-vulkan \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_VULKAN=ON \
  -DGGML_BACKEND_DL=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89      # sm_89 = RTX 4090 Laptop
cmake --build build-cuda-vulkan --target llama-server -j 16
```

Binary: `prism-src/build-cuda-vulkan/bin/llama-server` (needs the `*.so` files in
the same directory — keep them). `GGML_VULKAN=ON` is what exposes the 780M iGPU.

## 2. Start the server — max performance (MTP draft on the iGPU)

```bash
cd /mmc/denis/bench
GGML_VK_VISIBLE_DEVICES=0 /mmc/denis/prism-src/build-cuda-vulkan/bin/llama-server \
  -m models/bonsai-PTQ1_0-mtp.gguf \
  -ngl 99 -fa on -c 131072 -ctk q8_0 -ctv q8_0 -t 8 -np 1 \
  -dev CUDA0 -devd Vulkan0 \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0 \
  --reasoning-budget 8192 \
  --host 0.0.0.0 --port 8080
```

Gotchas:

- `GGML_VK_VISIBLE_DEVICES=0` hides the NVIDIA Vulkan device so the AMD 780M is
  the only `Vulkan0` (`--list-devices` to check). Without it the iGPU is ignored.
- `-dev CUDA0 -devd Vulkan0` pins the MTP draft model to the iGPU; the main model
  and KV cache stay on the 4090 (~156 t/s decode at c131k q8).
- `-fa on` is mandatory for this file (quantized KV cache needs flash attention).
- Sampling for this model: temp 1.0, top_p 0.95, top_k 20; request max_tokens >= 16384.

## 3. Build + run the ACP server (argus)

Plain cargo — no llama.cpp linked, no superbuild:

```bash
cd argus
cargo build --release      # -> target/release/argus
env -u LD_LIBRARY_PATH ACP_LLM_CONFIG=argus/config.json ./target/release/argus
# stdio ACP v2 (NDJSON); or: argus --bridge PORT for ACP over TCP
```

`argus/config.json` has a single profile pointing at the live server:

```json
"bonsai-2.5-ptq1_0-mtp-draft-igpu": {
  "url": "http://127.0.0.1:8080",
  "ctxSize": 131072,
  "sampling": { "temperature": 1.0, "top_p": 0.95, "top_k": 20 }
}
```

argus only health-checks that URL and talks HTTP to it — start the llama-server
from §2 first; argus will not start it for you.

### Sessions, elicitation and cancellation (ACP v2)

- **Persistent conversations** — every session is stored in `argus/sessions.db`
  (SQLite; the whole conversation is one JSON row, loaded with a single query).
  The sidebar lists them via `session/list`, resumes with `session/resume`
  (full replay), deletes with `session/delete`. The first user prompt is
  sent to the model to generate a short session title automatically.
- **Elicitation** — the agent can ask you structured questions mid-run via
  `elicitation/create` (rendered as QuickPick/InputBox in VS Code), e.g. when
  the warden blocks a shell command: you can approve running it anyway.
- **Cancellation** — `$/cancel_request` aborts an in-flight prompt,
  `tool_call/cancel` kills a running tool call (e.g. a long bash command).

## 4. Load and use the VS Code extension (`acp/vscode-extension/`)

The extension is local/private (not on the Marketplace), so install it from a
packaged `.vsix`. One-time setup:

```bash
cd acp/vscode-extension
npm install
npm run compile                                   # builds out/extension.js
npx --yes @vscode/vsce package --allow-missing-repository   # -> acp-local-llm-0.1.0.vsix
code --install-extension acp-local-llm-0.1.0.vsix
code --list-extensions | grep acp                 # should print local.acp-local-llm
```

Then in VS Code: **Developer: Reload Window** once so the freshly installed
extension activates (after that it starts automatically on every launch).

Using it graphically:

- **Secondary sidebar** (right-hand sidebar, where the Copilot Chat panel
  lives — same placement as the official Mistral Vibe extension, which also
  uses `secondarySidebar` with an Activity Bar fallback on VS Code < 1.106):
  the **ACP Local LLM** view renders the agent panel there — streamed answers,
  🧠 thinking blocks, tool calls with inline SVG icons, a green ✅ FINAL
  ANSWER block for the `final_answer` tool, and 🛡️ warden (overseer) notes
  collapsed by default. Start/Stop/Config buttons sit on top; the input box at
  the bottom sends `session/prompt`.
- **Native Chat view** (the Copilot chat tab): mention **`@acp-local-llm`**,
  or pick **Bonsai 2.5 PTQ1_0 + MTP (local)** in the model picker — the
  extension registers a chat participant and a language-model provider, so
  requests typed in the Chat view stream back into that same tab (thinking as
  a 🧠 blockquote, tool calls as progress lines, the final answer in bold).
  Note: the official Mistral Vibe VS Code extension does *not* use the native
  chat — it renders its own sidebar webview, like our Activity Bar panel.
- **Command palette** (`Ctrl+Shift+P`): the `ACP Local LLM: …` commands
  (Start/Stop/Restart Agent Server, Configure Model, Open Chat Panel, Status,
  Open Config).

Settings (declared by the extension, set via `Ctrl+,` → `acpLocalLlm` or
`settings.json`). **Open `/mmc/denis/bench` as the workspace folder** — the
extension then auto-detects `<workspace>/acp` and launches
`../argus/target/release/argus` with `../argus/config.json`, no settings needed.
If you open a different folder, set them explicitly:

| setting | value |
|---|---|
| `acpLocalLlm.serverDir` | `/mmc/denis/bench/acp` |
| `acpLocalLlm.configPath` | `/mmc/denis/bench/argus/config.json` |

Usage:

1. Start the llama-server first (§2 — argus expects it live on :8080).
2. `Ctrl+Shift+P` → **ACP Local LLM: Start Agent Server** (status bar shows the
   state; it spawns `argus/target/release/argus` with `ACP_LLM_CONFIG` pointing
   at the config above).
3. **ACP Local LLM: Chat** to talk to the tool-using agent, **Configure Model** to
   pick a profile from `argus/config.json`, **Status** / **Open Config** /
   **Stop Agent Server** / **Restart LLM Server** for the rest.

If you edit the extension source: `npm run compile`, re-package the vsix,
`code --install-extension --force <new>.vsix`, then **Developer: Reload Window**.

## Layout

```
├── models/bonsai-PTQ1_0-mtp.gguf          the only model
├── argus/                                 ACP v2 server (Rust, HTTP client only) + config.json
├── acp/vscode-extension/                  VS Code client
└── prism-src/build-cuda-vulkan/bin/llama-server   (+ its *.so libs)
```
