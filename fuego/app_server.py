"""Dedicated Fuego Desktop UI Server (LFM2.5-24B-A2B 4-bit Dynamic MoE Engine).

Automatically discovers LFM2.5-24B-A2B(-4bit) in both Fuego's own directory and sibling openLLMchat/models.
"""
from __future__ import annotations

import ast
import argparse
import http.server
import json
import mimetypes
import os
import re
import socketserver
import threading
import time
import urllib.parse
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
UI_DIR = PKG_DIR / "ui"
REPO_ROOT = PKG_DIR.parent.parent

SEARCH_DIRS = [
    PKG_DIR / "models",
    REPO_ROOT / "models",
    REPO_ROOT / "openLLMchat" / "models",
]


def discover_lfm25() -> dict:
    """Find LFM2.5-24B-A2B-4bit (ready) or raw LFM2.5-24B-A2B (needs convert) in local paths."""
    ready_dir = None
    raw_dir = None
    for base in SEARCH_DIRS:
        if not base.exists():
            continue
        for cand in (base / "LFM2.5-24B-A2B-4bit", base / "LFM2.5-24B-A2B"):
            if (cand / "core_q4.bin").exists():
                ready_dir = cand
                break
            if (cand / "model.safetensors.index.json").exists() or (cand / "model.safetensors").exists():
                raw_dir = raw_dir or cand
        if ready_dir:
            break
    return {
        "ready": ready_dir is not None,
        "ready_dir": str(ready_dir) if ready_dir else None,
        "raw_found": raw_dir is not None,
        "raw_dir": str(raw_dir) if raw_dir else None,
    }


class FuegoState:
    def __init__(self):
        self.lock = threading.Lock()
        self.engine = None
        self.loading = False
        self.dl_running = False
        self.dl_phase = "idle"
        self.dl_message = ""
        self.dl_error = None

    def load_engine(self, max_cached_experts: int = 580, max_seq_len: int = 32768, max_ram_mb: int = 4096, force_reload: bool = False):
        with self.lock:
            if self.engine is not None and not force_reload:
                return
            if self.engine is not None and force_reload:
                try:
                    self.engine.unload()
                except Exception:
                    pass
                self.engine = None
            info = discover_lfm25()
            if not info["ready"]:
                raise FileNotFoundError("LFM2.5-24B-A2B-4bit henuz hazir degil. Once Hugging Face'den indirin veya donusturun.")
            self.loading = True
        try:
            import importlib
            try:
                from .engine import load as fuego_load
            except ImportError:
                _pkg_root = str(Path(__file__).resolve().parent.parent)
                if _pkg_root not in sys.path:
                    sys.path.insert(0, _pkg_root)
                fuego_load = importlib.import_module("fuego.engine").load
            eng = fuego_load(info["ready_dir"], max_cached_experts=max_cached_experts, max_seq_len=max_seq_len, max_ram_mb=max_ram_mb)
            with self.lock:
                self.engine = eng
        finally:
            with self.lock:
                self.loading = False

    def start_download_or_convert(self):
        with self.lock:
            if self.dl_running:
                return
            self.dl_running = True
            self.dl_error = None
            self.dl_phase = "checking"
            self.dl_message = "Yerel LFM2.5-24B-A2B dosyalari kontrol ediliyor..."

        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            info = discover_lfm25()
            if info["ready"]:
                with self.lock:
                    self.dl_phase = "done"
                    self.dl_message = "LFM2.5-24B-A2B-4bit zaten hazir."
                return

            if not info["raw_found"]:
                with self.lock:
                    self.dl_phase = "downloading"
                    self.dl_message = "LiquidAI/LFM2.5-24B-A2B Hugging Face'den indiriliyor..."
                from huggingface_hub import snapshot_download
                target_raw = (REPO_ROOT / "openLLMchat" / "models" / "LFM2.5-24B-A2B") if (REPO_ROOT / "openLLMchat").exists() else (PKG_DIR / "models" / "LFM2.5-24B-A2B")
                target_raw.parent.mkdir(parents=True, exist_ok=True)
                snapshot_download(repo_id="LiquidAI/LFM2.5-24B-A2B", local_dir=str(target_raw), local_dir_use_symlinks=False)
                raw_path = target_raw
            else:
                raw_path = Path(info["raw_dir"])

            with self.lock:
                self.dl_phase = "converting"
                self.dl_message = "LFM2.5-24B-A2B 4-bit Fuego formatina donusturuluyor (<1 GB RAM)..."
            import fuego
            dst_path = raw_path.parent / "LFM2.5-24B-A2B-4bit"
            fuego.convert(raw_path, dst_path)

            with self.lock:
                self.dl_phase = "done"
                self.dl_message = "LFM2.5-24B-A2B-4bit hazir! GPU'ya yukleyebilirsiniz."
        except Exception as e:
            with self.lock:
                self.dl_phase = "error"
                self.dl_error = str(e)
                self.dl_message = f"Hata: {e}"
        finally:
            with self.lock:
                self.dl_running = False

    def status_dict(self) -> dict:
        disc = discover_lfm25()
        with self.lock:
            eng_stat = self.engine.get_status() if self.engine is not None else None
            return {
                "model": "LiquidAI/LFM2.5-24B-A2B",
                "loaded": self.engine is not None,
                "loading": self.loading,
                "ready_on_disk": disc["ready"],
                "raw_on_disk": disc["raw_found"],
                "ready_dir": disc["ready_dir"],
                "engine": eng_stat,
                "download": {
                    "running": self.dl_running,
                    "phase": self.dl_phase,
                    "message": self.dl_message,
                    "error": self.dl_error,
                },
            }


STATE = FuegoState()


class FuegoHandler(http.server.BaseHTTPRequestHandler):
    def _send_file(self, path: Path):
        resolved = path.resolve()
        if not resolved.is_relative_to(UI_DIR.resolve()) or not resolved.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        mime, _ = mimetypes.guess_type(str(resolved))
        if resolved.suffix == ".css":
            mime = "text/css"
        elif resolved.suffix == ".js":
            mime = "application/javascript"
        elif resolved.suffix == ".html":
            mime = "text/html"
        data = resolved.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        req = urllib.parse.urlparse(self.path).path
        if req in ("/", "/index.html"):
            self._send_file(UI_DIR / "index.html")
        elif req == "/api/status":
            d = STATE.status_dict()
            if STATE.engine is not None:
                d["settings"] = {"task_bonus": STATE.engine.task_bonus, "warmup_tokens": STATE.engine.warmup_tokens}
            self._send_json(200, d)
        elif req == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{"id": "LiquidAI/LFM2.5-24B-A2B", "object": "model", "owned_by": "fuego-local"}]
            })
        else:
            rel = req.lstrip("/")
            if rel and (UI_DIR / rel).is_file():
                self._send_file(UI_DIR / rel)
            else:
                self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        body = self._read_json()
        if self.path == "/api/load":
            try:
                STATE.load_engine(
                    max_cached_experts=int(body.get("max_cached_experts", 580)),
                    max_seq_len=int(body.get("max_seq_len", 32768)),
                    max_ram_mb=int(body.get("max_ram_mb", 4096)),
                )
                self._send_json(200, STATE.status_dict())
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path == "/api/reload":
            try:
                STATE.load_engine(
                    max_cached_experts=int(body.get("max_cached_experts", 580)),
                    max_seq_len=int(body.get("max_seq_len", 32768)),
                    max_ram_mb=int(body.get("max_ram_mb", 4096)),
                    force_reload=True,
                )
                if STATE.engine is not None:
                    if "task_bonus" in body:
                        STATE.engine.task_bonus = int(body["task_bonus"])
                    if "warmup_tokens" in body:
                        STATE.engine.warmup_tokens = int(body["warmup_tokens"])
                self._send_json(200, STATE.status_dict())
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path == "/api/settings":
            if STATE.engine is not None:
                if "task_bonus" in body:
                    STATE.engine.task_bonus = max(0, min(45, int(body["task_bonus"])))
                if "warmup_tokens" in body:
                    STATE.engine.warmup_tokens = max(0, min(64, int(body["warmup_tokens"])))
            self._send_json(200, STATE.status_dict())
            return

        if self.path == "/api/hf/download":
            STATE.start_download_or_convert()
            self._send_json(200, STATE.status_dict())
            return

        if self.path == "/v1/chat/completions":
            if STATE.engine is None:
                try:
                    STATE.load_engine()
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
                    return

            raw_msgs = list(body.get("messages", []))
            messages = []
            for m in raw_msgs:
                role = m.get("role", "user")
                c = m.get("content", "")
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                if role == "tool":
                    messages.append({"role": "user", "content": f"<tool_result name=\"{m.get('name','')}\">\n{c}\n</tool_result>"})
                elif role == "assistant" and m.get("tool_calls"):
                    tc_str = json.dumps(m["tool_calls"], ensure_ascii=False)
                    messages.append({"role": "assistant", "content": f"{c or ''}\n<tool_call>{tc_str}</tool_call>".strip()})
                else:
                    messages.append({"role": role, "content": c or ""})

            max_tokens = int(body.get("max_tokens", 4096))
            temperature = float(body.get("temperature", 0.7))
            top_p = float(body.get("top_p", 0.9))
            tool_mode = bool(body.get("tool_mode", False))
            openai_tools = body.get("tools") or []
            stream_mode = bool(body.get("stream", True))

            if openai_tools:
                tool_defs = []
                for t in openai_tools:
                    fn = t.get("function", t)
                    tool_defs.append({"name": fn.get("name"), "description": fn.get("description", ""), "parameters": fn.get("parameters", {})})
                ext_prompt = (
                    "\n\nAvailable tools (JSON):\n" + json.dumps(tool_defs, ensure_ascii=False) +
                    "\nWhen you need to call a tool, output ONLY:\n<tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\n"
                )
                if messages and messages[0].get("role") == "system":
                    messages[0] = {"role": "system", "content": messages[0]["content"] + ext_prompt}
                else:
                    messages.insert(0, {"role": "system", "content": ext_prompt.strip()})
            elif tool_mode:
                from fuego.tools import HIDDEN_TOOL_SYSTEM_PROMPT, execute_tool
                if messages and messages[0].get("role") == "system":
                    messages[0] = {
                        "role": "system",
                        "content": (messages[0].get("content", "") + HIDDEN_TOOL_SYSTEM_PROMPT).strip(),
                    }
                else:
                    messages.insert(0, {"role": "system", "content": HIDDEN_TOOL_SYSTEM_PROMPT.strip()})

            if not stream_mode:
                try:
                    with STATE.lock:
                        full_text = "".join(STATE.engine.chat_stream(
                            messages, max_new_tokens=max_tokens, temperature=temperature, top_p=top_p
                        ))
                    m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", full_text, flags=re.S) if openai_tools else None
                    if m_tc:
                        call_obj = json.loads(m_tc.group(1))
                        resp = {
                            "id": "chatcmpl-fuego",
                            "object": "chat.completion",
                            "model": "LiquidAI/LFM2.5-24B-A2B",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [{
                                        "id": "call_fuego_1",
                                        "type": "function",
                                        "function": {"name": call_obj.get("name", ""), "arguments": json.dumps(call_obj.get("arguments", {}), ensure_ascii=False)}
                                    }]
                                },
                                "finish_reason": "tool_calls"
                            }]
                        }
                    else:
                        resp = {
                            "id": "chatcmpl-fuego",
                            "object": "chat.completion",
                            "model": "LiquidAI/LFM2.5-24B-A2B",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}]
                        }
                    self._send_json(200, resp)
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                with STATE.lock:
                    max_turns = 4 if tool_mode else 1
                    for _turn in range(max_turns):
                        turn_text = ""
                        in_tool_tag = False
                        for delta in STATE.engine.chat_stream(
                            messages, max_new_tokens=max_tokens, temperature=temperature, top_p=top_p
                        ):
                            turn_text += delta
                            if tool_mode and ("<tool_call>" in turn_text or "<|tool_call_start|>" in turn_text):
                                in_tool_tag = True
                            if not in_tool_tag:
                                payload = {"choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            if tool_mode and ("</tool_call>" in turn_text or "<|tool_call_end|>" in turn_text):
                                break

                        if not tool_mode:
                            break

                        t_name, t_args = None, {}
                        m_json = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", turn_text, flags=re.S)
                        m_lfm = re.search(r"<\|tool_call_start\|>\s*\[?(.*?)\]?\s*<\|tool_call_end\|>", turn_text, flags=re.S)
                        if m_json:
                            try:
                                call_obj = json.loads(m_json.group(1))
                                t_name = call_obj.get("name", "")
                                t_args = call_obj.get("arguments", {})
                            except Exception as je:
                                t_name, t_args = "error", {"raw": str(je)}
                        elif m_lfm:
                            try:
                                node = ast.parse(m_lfm.group(1).strip(), mode="eval").body
                                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                                    t_name = node.func.id
                                    t_args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
                            except Exception as ae:
                                t_name, t_args = "error", {"raw": str(ae)}
                        if not t_name:
                            break

                        ev = {"tool_event": {"name": t_name, "status": "running"}}
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        t_res = execute_tool(t_name, t_args if isinstance(t_args, dict) else {})
                        ev_done = {"tool_event": {"name": t_name, "status": "done", "preview": t_res[:240]}}
                        self.wfile.write(f"data: {json.dumps(ev_done, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        messages.append({"role": "assistant", "content": turn_text})
                        messages.append({"role": "user", "content": f"<tool_result>\n{t_res}\n</tool_result>"})

                    self.wfile.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
                    self.wfile.flush()
            except Exception as e:
                self.wfile.write(f'data: {json.dumps({"error": str(e)})}\n\n'.encode("utf-8"))
                self.wfile.flush()
            return

        self._send_json(404, {"error": "Not found"})

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Fuego Dedicated Desktop UI Server")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    if discover_lfm25()["ready"]:
        def _bg_load():
            try:
                STATE.load_engine()
            except Exception as e:
                print(f"[Fuego] On yukleme atlandi: {e}")
        threading.Thread(target=_bg_load, daemon=True).start()

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), FuegoHandler) as httpd:
        print(f"[Fuego] Server ready at http://127.0.0.1:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
