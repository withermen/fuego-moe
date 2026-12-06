"""Sandboxed Tool System for Fuego: Isolated venv Python execution & DuckDuckGo Web Search."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

SANDBOX_ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = SANDBOX_ROOT / ".fuego_sandbox_venv"
WORK_ROOT = SANDBOX_ROOT / ".fuego_sandbox_work"


def ensure_sandbox_venv() -> Path:
    """Create an isolated Python virtual environment for sandboxed code execution if missing."""
    py_exe = VENV_DIR / "Scripts" / "python.exe"
    if py_exe.exists():
        return py_exe
    VENV_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "-m", "venv", str(VENV_DIR)], check=True, timeout=60)
    return py_exe


def run_python_sandbox(code: str, timeout_s: int = 15) -> str:
    """Execute Python code inside the isolated sandbox venv and temporary working directory."""
    py_exe = ensure_sandbox_venv()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="run_", dir=str(WORK_ROOT)))
    script_path = tmp_dir / "main.py"
    try:
        script_path.write_text(code, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["FUEGO_SANDBOX"] = "1"
        proc = subprocess.run(
            [str(py_exe), "-I", str(script_path)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        out = out.strip() or f"(Cikti yok, exit code: {proc.returncode})"
        if len(out) > 12000:
            out = out[:12000] + "\n... [cikti kisaltildi]"
        return out
    except subprocess.TimeoutExpired:
        return f"Hata: Python kodu {timeout_s} saniyelik zaman asimini asti."
    except Exception as e:
        return f"Sandbox hatasi: {e}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def web_search(query: str, max_results: int = 3) -> str:
    """Search the web via DuckDuckGo HTML endpoint and return clean snippets."""
    q = urllib.parse.quote_plus(query.strip())
    url = f"https://html.duckduckgo.com/html/?q={q}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return f"Web arama hatasi: {e}"

    blocks = re.findall(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
        raw,
        flags=re.S,
    )
    if not blocks:
        return "Arama sonucu bulunamadi."

    results = []
    for idx, (href, title_html, snip_html) in enumerate(blocks[:max_results], 1):
        title = html.unescape(re.sub(r"<[^>]+>", "", title_html)).strip()[:100]
        snip = html.unescape(re.sub(r"<[^>]+>", "", snip_html)).strip()[:180]
        results.append(f"{idx}. {title}\n   Ozet: {snip}")
    return "\n\n".join(results)


def execute_tool(name: str, arguments: dict) -> str:
    name = (name or "").strip().lower()
    if name == "web_search":
        return web_search(str(arguments.get("query", "")))
    if name == "run_python":
        return run_python_sandbox(str(arguments.get("code", "")))
    return f"Bilinmeyen arac: {name}"


HIDDEN_TOOL_SYSTEM_PROMPT = (
    "\n\n[HIDDEN_TOOL_RUNTIME]\n"
    "You have access to two local tools when needed to answer accurately or verify code:\n"
    "1) web_search: Search the internet for up-to-date information.\n"
    "   Arguments: {\"query\": \"search terms\"}\n"
    "2) run_python: Execute Python code inside an isolated virtual environment sandbox (no access to host files).\n"
    "   Arguments: {\"code\": \"python source code\"}\n\n"
    "When you want to use a tool, output ONLY a single block in this exact format and wait for <tool_result>:\n"
    "<tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"...\"}}</tool_call>\n"
    "or\n"
    "<tool_call>{\"name\": \"run_python\", \"arguments\": {\"code\": \"print(1+1)\"}}</tool_call>\n"
    "Do NOT fabricate tool outputs. Only call a tool when web lookup or Python execution is genuinely helpful."
)
