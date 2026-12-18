import argparse
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel
import uvicorn

load_dotenv()

app = FastAPI(title="workspace")

WORKSPACE_DIR = Path.cwd().resolve()
WORKSPACE_PIN = os.getenv("WORKSPACE_PIN", "").strip()
FENCE = "`" * 3

IGNORED_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    ".next", "dist", "build", ".idea", ".vscode"
}

MODELS = {
    "gemini": [
        {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (Fast Coding)"},
        {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon (Deep Reasoning)"},
        {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Ultra Fast)"},
    ],
    "claude": [
        {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
        {"id": "claude-opus-5-5", "label": "Claude Opus 5.5"},
        {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5"},
    ],
    "zai": [
        {"id": "glm-5.4", "label": "Z.ai GLM-5.4"},
        {"id": "glm-5.3", "label": "Z.ai GLM-5.3 (Agentic Coding)"},
        {"id": "glm-5.3-flash", "label": "Z.ai GLM-5.3-Flash"},
    ],
}

SYSTEM_PROMPT = (
    "You are an expert software engineer embedded inside the user's local VS Code workspace.\n"
    "When creating or modifying files in the workspace, output the COMPLETE updated file inside a fenced code block formatted exactly like this:\n\n"
    f"{FENCE}file:relative/path/to/file.ext\n"
    "<full file content here>\n"
    f"{FENCE}\n\n"
    "Rules:\n"
    "1. Always use relative paths from the project root (e.g., `src/app.py`).\n"
    "2. Output complete file contents inside `file:...` blocks so the user can apply them in one tap and open them directly in VS Code.\n"
    "3. Keep explanations concise and actionable."
)


# --- Helpers ---

def check_pin(x_pin: Optional[str]):
    if WORKSPACE_PIN and (x_pin or "").strip() != WORKSPACE_PIN:
        raise HTTPException(status_code=401, detail="Invalid or missing Workspace PIN.")


def safe_path(rel_path: str) -> Path:
    target = (WORKSPACE_DIR / rel_path).resolve()
    if WORKSPACE_DIR != target and WORKSPACE_DIR not in target.parents:
        raise HTTPException(status_code=400, detail="Path escapes workspace root.")
    return target


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def run_git(args: List[str]) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            ["git"] + args,
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as e:
        return {"ok": False, "stdout": "", "stderr": str(e)}


def open_in_vscode(target: Path) -> bool:
    code_bin = shutil.which("code") or shutil.which("code.cmd")
    if not code_bin:
        return False
    try:
        subprocess.Popen([code_bin, str(WORKSPACE_DIR), "-r", str(target)])
        return True
    except Exception:
        return False


def extract_file_edits(text: str) -> List[Dict[str, str]]:
    pattern = re.compile(rf"{FENCE}file:([^\n\r`]+)\r?\n(.*?){FENCE}", re.DOTALL)
    edits = []
    for match in pattern.finditer(text):
        rel_path = match.group(1).strip()
        content = match.group(2)
        edits.append({"path": rel_path, "content": content})
    return edits


# --- AI Provider Routing ---

def call_ai(provider: str, model: str, messages: List[Dict[str, str]], context_files: List[str]) -> str:
    context_blocks = []
    for rel in context_files:
        p = safe_path(rel)
        if p.is_file():
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
                context_blocks.append(f"### File: `{rel}`\n{FENCE}\n{content}\n{FENCE}")
            except Exception as e:
                context_blocks.append(f"### File: `{rel}` (Error reading: {e})")

    system_with_context = SYSTEM_PROMPT
    if context_blocks:
        system_with_context += "\n\nAttached Workspace Files:\n\n" + "\n\n".join(context_blocks)

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set in .env")
        client = genai.Client(api_key=api_key)
        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
        ]
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_with_context,
                temperature=0.3,
            ),
        )
        return resp.text or ""

    elif provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise HTTPException(status_code=400, detail="ANTHROPIC_API_KEY is not set in .env")
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=8192,
            system=system_with_context,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
        )
        return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")

    elif provider == "zai":
        api_key = os.getenv("ZAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=400, detail="ZAI_API_KEY is not set in .env")
        base_url = os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4/").strip()
        client = OpenAI(api_key=api_key, base_url=base_url)
        full_messages = [{"role": "system", "content": system_with_context}] + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        resp = client.chat.completions.create(
            model=model,
            messages=full_messages,
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""

    raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")


# --- API Models ---

class ChatRequest(BaseModel):
    provider: str
    model: str
    messages: List[Dict[str, str]]
    context_files: List[str] = []


class ApplyEditRequest(BaseModel):
    path: str
    content: str
    open_vscode: bool = True


class OpenVSCodeRequest(BaseModel):
    path: str = "."


class GitCommitRequest(BaseModel):
    message: str


# --- Routes ---

@app.get("/api/info")
def api_info(x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    return {
        "workspace_name": WORKSPACE_DIR.name,
        "workspace_path": str(WORKSPACE_DIR),
        "branch": branch["stdout"] if branch["ok"] else "no-git",
        "models": MODELS,
        "vscode_available": bool(shutil.which("code") or shutil.which("code.cmd")),
        "pin_required": bool(WORKSPACE_PIN),
    }


@app.get("/api/files")
def api_files(x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    files = []
    for root, dirs, filenames in os.walk(WORKSPACE_DIR):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith(".env"):
                continue
            full_path = Path(root) / fname
            rel = full_path.relative_to(WORKSPACE_DIR).as_posix()
            files.append(rel)
            if len(files) >= 500:
                break
        if len(files) >= 500:
            break
    return {"files": files}


@app.get("/api/file")
def api_read_file(path: str, x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    p = safe_path(path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return {"path": path, "content": p.read_text(encoding="utf-8", errors="replace")}


@app.post("/api/chat")
def api_chat(req: ChatRequest, x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    reply = call_ai(req.provider, req.model, req.messages, req.context_files)
    edits = extract_file_edits(reply)
    return {"reply": reply, "edits": edits}


@app.post("/api/apply")
def api_apply(req: ApplyEditRequest, x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    target = safe_path(req.path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    opened = open_in_vscode(target) if req.open_vscode else False
    status = run_git(["status", "--short"])
    return {
        "ok": True,
        "path": req.path,
        "opened_in_vscode": opened,
        "git_status": status["stdout"],
    }


@app.post("/api/vscode/open")
def api_vscode_open(req: OpenVSCodeRequest, x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    target = safe_path(req.path)
    opened = open_in_vscode(target)
    if not opened:
        raise HTTPException(status_code=500, detail="VS Code CLI ('code') not found in PATH.")
    return {"ok": True, "opened": req.path}


@app.get("/api/git/status")
def api_git_status(x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status = run_git(["status", "--short"])
    diff = run_git(["diff", "--stat"])
    remote = run_git(["remote", "get-url", "origin"])
    return {
        "is_repo": branch["ok"],
        "branch": branch["stdout"],
        "status": status["stdout"],
        "diff_stat": diff["stdout"],
        "remote": remote["stdout"] if remote["ok"] else "",
    }


@app.post("/api/git/commit")
def api_git_commit(req: GitCommitRequest, x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Commit message cannot be empty.")
    add_res = run_git(["add", "-A"])
    if not add_res["ok"]:
        raise HTTPException(status_code=500, detail=add_res["stderr"] or "git add failed")
    commit_res = run_git(["commit", "-m", req.message.strip()])
    if not commit_res["ok"]:
        raise HTTPException(status_code=400, detail=commit_res["stderr"] or commit_res["stdout"])
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])["stdout"]
    return {
        "ok": True,
        "commit_output": commit_res["stdout"],
        "branch": branch,
        "ask_push": True,
    }


@app.post("/api/git/push")
def api_git_push(x_pin: Optional[str] = Header(default=None)):
    check_pin(x_pin)
    push_res = run_git(["push"])
    if not push_res["ok"]:
        raise HTTPException(status_code=500, detail=push_res["stderr"] or push_res["stdout"])
    return {
        "ok": True,
        "output": push_res["stdout"] or push_res["stderr"] or "Pushed to remote.",
    }


# --- Responsive Any-Device Web UI ---

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>workspace — AI + VS Code Bridge</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500..800&family=Instrument+Sans:wght@400..700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #ffffff;
      --surface: #f5f6f8;
      --hover: #eceef2;
      --border: #e2e5ea;
      --text: #15181f;
      --muted: #667085;
      --accent: #3d3df5;
      --accent-soft: #eeefff;
      --green: #0b7a4b;
      --red: #c9342f;
      --code-bg: #f6f7f9;
      --display: "Bricolage Grotesque", "Instrument Sans", system-ui, sans-serif;
      --sans: "Instrument Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    * { box-sizing: border-box; scrollbar-width: thin; scrollbar-color: #cfd4dc transparent; }
    body {
      margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text);
      height: 100dvh; display: flex; flex-direction: column; -webkit-font-smoothing: antialiased;
    }
    :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

    /* Header */
    header {
      background: var(--bg); border-bottom: 1px solid var(--border);
      padding: 12px 18px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .wordmark { font-family: var(--display); font-weight: 800; font-size: 1.3rem; letter-spacing: -0.03em; }
    .badge {
      font-family: var(--mono); font-size: 0.74rem; background: var(--surface); color: var(--muted);
      padding: 3px 9px; border-radius: 6px; border: 1px solid var(--border);
    }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

    /* Form controls */
    select, button, input, textarea {
      font-family: var(--sans); font-size: 0.88rem; color: var(--text); background: var(--bg);
      border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px;
    }
    select { padding-right: 8px; }
    input:focus, textarea:focus, select:focus { border-color: var(--accent); outline: none; box-shadow: 0 0 0 3px var(--accent-soft); }
    button { cursor: pointer; font-weight: 500; transition: background 0.15s, border-color 0.15s; }
    button:hover { background: var(--hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.primary:hover { background: #2f2fd8; border-color: #2f2fd8; }
    button.success { background: var(--text); border-color: var(--text); color: #fff; }
    button.success:hover { background: #2b303b; border-color: #2b303b; }
    button.danger { background: var(--red); border-color: var(--red); color: #fff; }
    button.mini { padding: 2px 8px; font-size: 0.74rem; border-radius: 6px; }
    .sidebar-toggle { display: none; }

    /* Layout */
    main { flex: 1; display: flex; overflow: hidden; position: relative; }
    aside {
      width: 280px; background: var(--surface); border-right: 1px solid var(--border);
      display: flex; flex-direction: column; overflow: hidden;
    }
    .aside-header {
      padding: 14px 14px 10px; font-family: var(--display); font-size: 0.95rem; font-weight: 700;
      letter-spacing: -0.01em; display: flex; justify-content: space-between; align-items: center;
    }
    .file-list { flex: 1; overflow-y: auto; padding: 0 8px 10px; }
    .file-item {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      padding: 5px 8px; border-radius: 6px; font-family: var(--mono); font-size: 0.76rem; cursor: pointer;
    }
    .file-item:hover { background: var(--hover); }
    .file-item:has(input:checked) { background: var(--accent-soft); }
    .file-item label { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 0; cursor: pointer; }
    .file-item label span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .file-item input { accent-color: var(--accent); margin: 0; padding: 0; }
    .file-item button { opacity: 0; }
    .file-item:hover button, .file-item button:focus-visible { opacity: 1; }

    /* Chat */
    .chat-area { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-width: 0; }
    #messages {
      flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 16px;
      padding: 28px max(16px, calc((100% - 780px) / 2));
    }
    #messages:empty::before {
      content: "What should we change?";
      margin-top: 14vh; font-family: var(--display); font-weight: 800;
      font-size: clamp(2rem, 6vw, 3rem); line-height: 1.05; letter-spacing: -0.035em;
    }
    #messages:empty::after {
      content: "Tick files in the sidebar to send them along as context, then describe the edit you want.";
      color: var(--muted); max-width: 38ch; line-height: 1.55;
    }
    .msg {
      padding: 12px 16px; line-height: 1.6; font-size: 0.95rem;
      white-space: pre-wrap; word-break: break-word;
    }
    .msg.user {
      align-self: flex-end; max-width: 82%; background: var(--text); color: #fff;
      border-radius: 16px 16px 4px 16px;
    }
    .msg.assistant {
      align-self: flex-start; width: 100%; background: var(--bg);
      border: 1px solid var(--border); border-radius: 16px 16px 16px 4px;
    }
    .edit-card {
      margin-top: 12px; background: var(--code-bg); border: 1px solid var(--border);
      border-radius: 10px; overflow: hidden; white-space: normal;
    }
    .edit-card-header {
      display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 8px 8px 8px 12px;
      background: var(--bg); border-bottom: 1px solid var(--border);
      font-family: var(--mono); font-size: 0.78rem; font-weight: 500;
    }
    .edit-card-header button { padding: 5px 10px; font-size: 0.78rem; }
    pre {
      margin: 0; padding: 12px; overflow: auto; max-height: 240px;
      font-family: var(--mono); font-size: 0.78rem; line-height: 1.55; white-space: pre;
    }

    /* Composer */
    .composer {
      background: var(--bg); padding: 12px max(16px, calc((100% - 780px) / 2)) 18px;
      display: flex; gap: 10px; align-items: flex-end;
    }
    .composer textarea {
      flex: 1; resize: none; min-height: 48px; max-height: 150px; font-size: 0.95rem;
      border-radius: 12px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(21, 24, 31, 0.06);
    }
    .composer button { height: 48px; border-radius: 12px; padding: 0 22px; font-weight: 600; }

    /* Git modal */
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(21, 24, 31, 0.32); display: none;
      align-items: center; justify-content: center; padding: 16px; z-index: 50;
    }
    .modal {
      background: var(--bg); border: 1px solid var(--border); border-radius: 14px; max-width: 520px; width: 100%;
      padding: 22px; box-shadow: 0 24px 60px rgba(21, 24, 31, 0.18);
    }
    .modal h3 { margin: 0 0 4px; font-family: var(--display); font-size: 1.25rem; letter-spacing: -0.02em; }
    .git-box {
      background: var(--code-bg); border: 1px solid var(--border); padding: 10px 12px; border-radius: 8px;
      font-family: var(--mono); font-size: 0.78rem; line-height: 1.55; max-height: 180px; overflow-y: auto;
      white-space: pre-wrap; margin: 12px 0;
    }
    .modal input[type="text"] { padding: 10px 12px; }
    .push-text { margin: 0 0 10px; font-weight: 600; color: var(--accent); }
    .modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }

    @media (max-width: 768px) {
      .sidebar-toggle { display: inline-block; }
      aside { display: none; position: absolute; inset: 0; width: 100%; z-index: 40; border-right: 0; }
      aside.open { display: flex; }
      .file-item button { opacity: 1; }
      select, input, textarea { font-size: 16px; }
      .msg.user { max-width: 92%; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <button class="sidebar-toggle" onclick="toggleSidebar()" title="Toggle files">Files</button>
      <span class="wordmark">workspace</span>
      <span class="badge" id="projectBadge">loading...</span>
    </div>
    <div class="controls">
      <select id="providerSelect" onchange="updateModelDropdown()">
        <option value="gemini">Gemini</option>
        <option value="claude">Claude</option>
        <option value="zai">Z.ai</option>
      </select>
      <select id="modelSelect"></select>
      <button onclick="openVSCode('.')">Open in VS Code</button>
      <button class="success" onclick="openGitModal()">Commit &amp; push</button>
    </div>
  </header>

  <main>
    <aside id="sidebar">
      <div class="aside-header">
        <span>Context files</span>
        <button class="mini" onclick="loadFiles()">Refresh</button>
      </div>
      <div class="file-list" id="fileList"></div>
    </aside>

    <section class="chat-area">
      <div id="messages"></div>
      <div class="composer">
        <textarea id="promptInput" rows="2" placeholder="Ask Gemini, Claude, or Z.ai to edit files in your VS Code workspace..." onkeydown="if(event.key==='Enter' && !event.shiftKey){event.preventDefault();sendMessage();}"></textarea>
        <button class="primary" id="sendBtn" onclick="sendMessage()">Send</button>
      </div>
    </section>
  </main>

  <!-- Git Commit & Push Confirmation Modal -->
  <div class="modal-backdrop" id="gitModal">
    <div class="modal">
      <h3 id="gitModalTitle">Git changes</h3>
      <div class="git-box" id="gitStatusBox">Checking repository...</div>
      <div id="commitForm">
        <input type="text" id="commitMsgInput" placeholder="Commit message (e.g., feat: update handler)" style="width:100%;" />
        <div class="modal-actions">
          <button onclick="closeGitModal()">Cancel</button>
          <button class="primary" onclick="commitChanges()">Commit locally</button>
        </div>
      </div>
      <div id="pushConfirmBox" style="display:none; margin-top:14px; padding-top:14px; border-top:1px solid var(--border);">
        <p class="push-text" id="pushPromptText">
          Committed locally. Do you want to git push to remote now?
        </p>
        <div class="modal-actions">
          <button onclick="closeGitModal()">No, keep local</button>
          <button class="success" onclick="confirmGitPush()">Yes, git push</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    let modelsMap = {};
    let chatHistory = [];
    let selectedFiles = new Set();
    let pin = localStorage.getItem("workspace_pin") || "";

    function apiHeaders() {
      const h = { "Content-Type": "application/json" };
      if (pin) h["X-Pin"] = pin;
      return h;
    }

    async function apiFetch(url, opts = {}) {
      opts.headers = { ...apiHeaders(), ...(opts.headers || {}) };
      let res = await fetch(url, opts);
      if (res.status === 401) {
        pin = prompt("Enter Workspace PIN:") || "";
        localStorage.setItem("workspace_pin", pin);
        opts.headers["X-Pin"] = pin;
        res = await fetch(url, opts);
      }
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Request failed");
      }
      return res.json();
    }

    async function init() {
      try {
        const info = await apiFetch("/api/info");
        modelsMap = info.models;
        document.getElementById("projectBadge").textContent = `${info.workspace_name} (${info.branch})`;
        updateModelDropdown();
        await loadFiles();
      } catch (e) {
        alert("Initialization error: " + e.message);
      }
    }

    function updateModelDropdown() {
      const provider = document.getElementById("providerSelect").value;
      const modelSelect = document.getElementById("modelSelect");
      modelSelect.innerHTML = "";
      (modelsMap[provider] || []).forEach(m => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.label;
        modelSelect.appendChild(opt);
      });
    }

    async function loadFiles() {
      const data = await apiFetch("/api/files");
      const list = document.getElementById("fileList");
      list.innerHTML = "";
      data.files.forEach(f => {
        const row = document.createElement("div");
        row.className = "file-item";
        const checked = selectedFiles.has(f) ? "checked" : "";
        row.innerHTML = `
          <label title="${f}">
            <input type="checkbox" ${checked} onchange="toggleFile('${f}', this.checked)" />
            <span>${f}</span>
          </label>
          <button class="mini" onclick="openVSCode('${f}')" title="Open in PC VS Code">VS</button>
        `;
        list.appendChild(row);
      });
    }

    function toggleFile(path, isChecked) {
      if (isChecked) selectedFiles.add(path);
      else selectedFiles.delete(path);
    }

    function toggleSidebar() {
      document.getElementById("sidebar").classList.toggle("open");
    }

    async function openVSCode(path) {
      try {
        await apiFetch("/api/vscode/open", {
          method: "POST",
          body: JSON.stringify({ path })
        });
      } catch (e) {
        alert(e.message);
      }
    }

    function appendMessage(role, text, edits = []) {
      const box = document.getElementById("messages");
      const div = document.createElement("div");
      div.className = `msg ${role}`;
      div.textContent = text;

      edits.forEach(edit => {
        const card = document.createElement("div");
        card.className = "edit-card";
        const header = document.createElement("div");
        header.className = "edit-card-header";
        header.innerHTML = `<span>${edit.path}</span>`;

        const btn = document.createElement("button");
        btn.className = "success";
        btn.textContent = "Apply & Open in VS Code";
        btn.onclick = async () => {
          btn.disabled = true;
          btn.textContent = "Applying...";
          try {
            const res = await apiFetch("/api/apply", {
              method: "POST",
              body: JSON.stringify({ path: edit.path, content: edit.content, open_vscode: true })
            });
            btn.textContent = res.opened_in_vscode ? "Applied & Opened in VS Code" : "Applied to Disk";
            await loadFiles();
            setTimeout(() => openGitModal(true), 400);
          } catch (e) {
            btn.disabled = false;
            btn.textContent = "Apply & Open in VS Code";
            alert(e.message);
          }
        };

        header.appendChild(btn);
        const pre = document.createElement("pre");
        pre.textContent = edit.content;
        card.appendChild(header);
        card.appendChild(pre);
        div.appendChild(card);
      });

      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    async function sendMessage() {
      const input = document.getElementById("promptInput");
      const text = input.value.trim();
      if (!text) return;

      input.value = "";
      appendMessage("user", text);
      chatHistory.push({ role: "user", content: text });

      const btn = document.getElementById("sendBtn");
      btn.disabled = true;
      btn.textContent = "Thinking...";

      try {
        const provider = document.getElementById("providerSelect").value;
        const model = document.getElementById("modelSelect").value;
        const res = await apiFetch("/api/chat", {
          method: "POST",
          body: JSON.stringify({
            provider,
            model,
            messages: chatHistory,
            context_files: Array.from(selectedFiles)
          })
        });
        chatHistory.push({ role: "assistant", content: res.reply });
        appendMessage("assistant", res.reply, res.edits || []);
      } catch (e) {
        appendMessage("assistant", "Error: " + e.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Send";
      }
    }

    async function openGitModal(fromApply = false) {
      const modal = document.getElementById("gitModal");
      const statusBox = document.getElementById("gitStatusBox");
      const commitForm = document.getElementById("commitForm");
      const pushBox = document.getElementById("pushConfirmBox");

      modal.style.display = "flex";
      pushBox.style.display = "none";
      commitForm.style.display = "block";
      statusBox.textContent = "Checking git status...";

      try {
        const st = await apiFetch("/api/git/status");
        if (!st.is_repo) {
          statusBox.textContent = "This directory is not a Git repository yet.";
          commitForm.style.display = "none";
          return;
        }
        if (!st.status) {
          statusBox.textContent = `Branch: ${st.branch}\nWorking tree clean. No uncommitted changes.`;
          commitForm.style.display = "none";
          pushBox.style.display = "block";
          document.getElementById("pushPromptText").textContent =
            `Working tree clean on '${st.branch}'. Do you want to git push existing commits to remote?`;
          return;
        }
        statusBox.textContent = `Branch: ${st.branch}\n\n${st.status}\n\n${st.diff_stat}`;
        if (fromApply && !document.getElementById("commitMsgInput").value) {
          document.getElementById("commitMsgInput").value = "chore: apply AI workspace updates";
        }
      } catch (e) {
        statusBox.textContent = "Git error: " + e.message;
      }
    }

    function closeGitModal() {
      document.getElementById("gitModal").style.display = "none";
    }

    async function commitChanges() {
      const msg = document.getElementById("commitMsgInput").value.trim();
      if (!msg) return alert("Please enter a commit message.");
      try {
        const res = await apiFetch("/api/git/commit", {
          method: "POST",
          body: JSON.stringify({ message: msg })
        });
        document.getElementById("commitMsgInput").value = "";
        document.getElementById("commitForm").style.display = "none";
        document.getElementById("gitStatusBox").textContent = res.commit_output;
        document.getElementById("pushPromptText").textContent =
          `Committed to '${res.branch}'. Do you want to git push this to remote now?`;
        document.getElementById("pushConfirmBox").style.display = "block";
      } catch (e) {
        alert("Commit failed: " + e.message);
      }
    }

    async function confirmGitPush() {
      const pushBox = document.getElementById("pushConfirmBox");
      try {
        const res = await apiFetch("/api/git/push", { method: "POST" });
        document.getElementById("gitStatusBox").textContent += `\n\nPush result:\n${res.output}`;
        pushBox.style.display = "none";
        setTimeout(closeGitModal, 1400);
      } catch (e) {
        alert("git push failed: " + e.message);
      }
    }

    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_UI


def main():
    global WORKSPACE_DIR
    parser = argparse.ArgumentParser(description="workspace — Multi-AI + VS Code Bridge")
    parser.add_argument("--dir", default=".", help="Path to your VS Code project directory")
    parser.add_argument("--port", type=int, default=8420, help="Port to listen on")
    args = parser.parse_args()

    WORKSPACE_DIR = Path(args.dir).resolve()
    lan_ip = get_lan_ip()

    print("\n==================================================")
    print(f"  workspace active on: {WORKSPACE_DIR}")
    print(f"  PC Browser URL:      http://localhost:{args.port}")
    print(f"  Phone / LAN URL:     http://{lan_ip}:{args.port}")
    print("==================================================\n")

    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()