"""Built-in model for the dmriplat assistant: a small model fine-tuned on dmriplat's own tools
(IBM Granite 4 350M, Apache 2.0), run with ONNX Runtime — no model server needed.

Installed with ``dmri-models install assistant`` (downloaded from the dmriplat release, about 0.43 GB; ~1 GB of memory while
answering). The model was trained without the tool list in its prompt (it has learned the tools),
so prompts are short and answers come in a few seconds on a laptop CPU.

Files in the model folder: ``model.onnx`` (int8 weights, key/value cache), ``tokenizer.json``,
``config.json`` (layers, heads, special tokens).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_CACHE: dict = {}


RELEASE = "https://github.com/mohammadhadiaarabi/dmriplat/releases/download/v0.32.0/"
ASSISTANT_FILES = [   # the model in two pieces (GitHub release assets), with their SHA-256
    ("dmriplat-assistant-2-part1.zip", "25dc64648214713d201fcc53901546af0cee6523b8cbaea0e6c4e0e6b42dda06"),
    ("dmriplat-assistant-2-part2.zip", "e69e94660d14462cd3e40444c6a4db04f940afc008967fb71b4fdf7bbacd07ae"),
]


MODEL_VERSION = 2          # the model this dmriplat ships (config.json "model_version"; the first had none)


def installed_version(path=None) -> int:
    """Version of the installed model (0: none)."""
    d = Path(path) if path else model_dir()
    try:
        return int(json.loads((d / "config.json").read_text(encoding="utf-8")).get("model_version", 1))
    except (OSError, ValueError):
        return 0


def model_dir() -> Path:
    import os
    return Path(os.environ.get("DMRIPLAT_MODELS", Path.home() / ".dmriplat" / "models")) / "assistant"


def install(source=None, dest=None) -> Path:
    """Install the assistant's model from a folder or zip (model.onnx, tokenizer.json, config.json)."""
    import shutil
    import tempfile
    import zipfile
    d = Path(dest) if dest else model_dir()
    if source is None:
        source = download()
    src = Path(source).expanduser()
    with tempfile.TemporaryDirectory() as t:
        if src.is_file() and zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                z.extractall(t)
            hits = list(Path(t).rglob("model.onnx"))
            src = hits[0].parent if hits else Path(t)
        parts = sorted(src.glob("model.onnx.part*")) if src.is_dir() else []
        if parts and not (src / "model.onnx").exists():     # a model sent in pieces: joined here
            joined = Path(t) / "joined"
            joined.mkdir(exist_ok=True)
            with open(joined / "model.onnx", "wb") as out:
                for part in parts:
                    out.write(part.read_bytes())
            for f in ("tokenizer.json", "config.json"):
                shutil.copy2(src / f, joined / f)
            src = joined
        if not available(src):
            raise FileNotFoundError(f"{source}: needs model.onnx, tokenizer.json and config.json")
        d.mkdir(parents=True, exist_ok=True)
        for f in ("model.onnx", "tokenizer.json", "config.json"):
            shutil.copy2(src / f, d / f)
    ensure_runtime()
    return d


def download(folder=None) -> Path:
    """Download the model's pieces from the dmriplat release, check them, unpack them together."""
    import hashlib
    import tempfile
    import urllib.request
    import zipfile
    out = Path(folder) if folder else Path(tempfile.mkdtemp(prefix="dmriplat-assistant-"))
    out.mkdir(parents=True, exist_ok=True)
    for name, sha in ASSISTANT_FILES:
        f = out / name
        print(f"downloading {name} …", flush=True)
        urllib.request.urlretrieve(RELEASE + name, f)
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != sha:
            raise RuntimeError(f"{name}: checksum mismatch (download damaged?); try again")
        with zipfile.ZipFile(f) as z:
            z.extractall(out)
        f.unlink()
    return out


def ensure_runtime() -> None:
    """ONNX Runtime and the tokenizer library (small wheels); installed if missing."""
    import subprocess
    import sys
    for mod in ("onnxruntime", "tokenizers"):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", mod], check=True)


def available(path=None) -> bool:
    d = Path(path) if path else model_dir()
    return all((d / f).exists() for f in ("model.onnx", "tokenizer.json", "config.json"))


def _tojson(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def render(messages: list) -> str:
    """The chat as the model saw it in training (Granite 4 format, no tool list)."""
    out = []
    sysmsg = messages[0]["content"] if messages and messages[0]["role"] == "system" else \
        "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
    out.append("<|start_of_role|>system<|end_of_role|>" + sysmsg + "<|end_of_text|>\n")
    body = messages[1:] if messages and messages[0]["role"] == "system" else messages
    for i, m in enumerate(body):
        role, content = m["role"], m.get("content") or ""
        if role == "user" or role == "system":
            out.append(f"<|start_of_role|>{role}<|end_of_role|>{content}<|end_of_text|>\n")
        elif role == "assistant":
            s = "<|start_of_role|>assistant<|end_of_role|>" + content
            for j, tc in enumerate(m.get("tool_calls") or []):
                f = tc.get("function", tc)
                if (j == 0 and content) or j > 0:
                    s += "\n"
                args = f.get("arguments")
                s += '<tool_call>\n{"name": "' + f["name"] + '", "arguments": ' + (args if isinstance(args, str) else _tojson(args or {})) + "}\n</tool_call>"
            out.append(s + "<|end_of_text|>\n")
        elif role == "tool":
            prev = body[i - 1]["role"] if i > 0 else None
            nxt = body[i + 1]["role"] if i + 1 < len(body) else None
            s = "<|start_of_role|>user<|end_of_role|>" if prev != "tool" else ""
            s += "\n<tool_response>\n" + content + "\n</tool_response>"
            if nxt != "tool":
                s += "<|end_of_text|>\n"
            out.append(s)
    out.append("<|start_of_role|>assistant<|end_of_role|>")
    return "".join(out)


class LocalModel:
    def __init__(self, path=None, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = Path(path) if path else model_dir()
        self.cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok = tok if hasattr(tok, "encode") else tok.compile()   # tokenizers ≥ 1.0 encodes with a compiled tokenizer
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.eos = int(self.cfg.get("eos_token_id", 100257))

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        L, KV, D = self.cfg["num_hidden_layers"], self.cfg["num_key_value_heads"], self.cfg["head_dim"]
        pk = np.zeros((L, 1, KV, 0, D), np.float32)
        pv = pk
        x = np.array([ids], np.int64)
        out = []
        for _ in range(max_new_tokens):
            logits, pk, pv = self.sess.run(None, {"input_ids": x, "past_k": pk, "past_v": pv})
            t = int(np.argmax(logits[0]))
            if t == self.eos:
                break
            out.append(t)
            x = np.array([[t]], np.int64)
        return self.tok.decode(out, skip_special_tokens=True)


def get_model(path=None) -> LocalModel:
    key = str(path or model_dir())
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = LocalModel(path)
    return _CACHE[key]


def parse(text: str) -> dict:
    """Model output → {"content", "tool_calls": [{"name", "arguments"}]}."""
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S):
        try:
            d = json.loads(m.group(1))
            calls.append({"name": d.get("name", ""), "arguments": d.get("arguments") or {}})
        except ValueError:
            pass
    content = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S).strip()
    return {"content": content, "tool_calls": calls}


def chat_turn(messages: list, path=None) -> dict:
    return parse(get_model(path).generate(render(messages)))
