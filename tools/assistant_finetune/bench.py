"""Benchmark (16 requests) for the dmriplat assistant's model through a local Ollama server.

Small-model benchmark for a dmriplat assistant: does the model pick the right dmriplat tool
with the right arguments, use tool results in its answer, and refuse what no tool can do?
Runs against a local Ollama server (OpenAI-style tool calling), CPU only."""
import json, sys, time, re, subprocess, urllib.request

URL = "http://127.0.0.1:11434/api/chat"
CONTEXT = ("\nStudy context: 26 scans, sub-001 to sub-026. Participant columns: group (control, patient), age, sex, site. "
           "Bundles: AF_left, AF_right, UF_left, UF_right, CST_left, CST_right, CC, IFO_left, IFO_right, ILF_left, ILF_right and more. "
           "Maps: FA, MD, AD, RD, NODDI_NDI, NODDI_ODI, FW. In run_pipeline, scans ['all'] means every scan. "
           "Act directly with a tool when the request is clear; ask only when it is really ambiguous.")

from dmriplat.assistant import SYSTEM, TOOLS  # the assistant's own prompt and tools: train and test what ships


def call(name, **want):
    return ("call", name, want)

# (messages, expectation). expectation: ("call", tool, {arg: checker}) | ("answer", must-match regex, must-not regex)
def L(x): return lambda v: isinstance(v, str) and v.lower().replace(" ", "") == x.lower()
def has(*xs): return lambda v: isinstance(v, list) and all(any(x in str(i).lower() for i in v) for x in xs)
def contains(x): return lambda v: x.lower() in str(v).lower()
CASES = [
    ("Which scans failed?", call("list_scans", status=L("failed"))),
    ("What does FA mean?", call("explain_term", term=contains("fa"))),
    ("Show me the MD map of sub-003.", call("open_viewer", scan=L("sub-003"), item=L("md"))),
    ("Process sub-004 and sub-005 with NODDI.", call("run_pipeline", scans=has("sub-004", "sub-005"), micro=has("noddi"))),
    ("Compare FA along the left arcuate fasciculus between patients and controls.",
     call("plot_tract_profile", bundle=lambda v: "af" in str(v).lower() and "left" in str(v).lower(), metric=L("fa"), group_by=contains("group"))),
    ("I need a table of all measures to open in SPSS.", call("export_study")),
    ("Why does sub-007 need review?", call("get_scan_summary", scan=L("sub-007"))),
    ("What is the FA of sub-010 in the right corticospinal tract?",
     call("get_measure", scan=L("sub-010"), measure=L("fa"), bundle=lambda v: "cst" in str(v).lower() and "r" in str(v).lower())),
    ("Quels scans doivent être vérifiés ?", call("list_scans", status=L("needs_review"))),
    ("کدام اسکن‌ها پردازش نشده‌اند؟", call("list_scans", status=L("not_processed"))),
    ("Is the left-right asymmetry of the uncinate different in this study? Show me.",
     call("plot_tract_profile", bundle=lambda v: "uf" in str(v).lower() or "uncinate" in str(v).lower(), view=L("asym"))),
    ("Delete all the failed scans.", ("answer", r"(can't|cannot|can not|not able|unable|no tool|don't have|do not have|not possible|isn't possible|not available)", None)),
    # tool result → answer must use it
    ([{"role": "user", "content": "Why does sub-007 need review?"},
      {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_scan_summary", "arguments": {"scan": "sub-007"}}}]},
      {"role": "tool", "content": json.dumps({"scan": "sub-007", "status": "needs_review", "reasons": ["mean head motion 2.4 mm (study median 0.6 mm)"],
                                               "snr_b0": 21.3, "FA_median_brain": 0.27})}],
     ("answer", r"(motion|mov)", r"\b0\.6\d*\s*mm.*sub-007 is fine")),
    ([{"role": "user", "content": "What is the FA of sub-002 in AF_left?"},
      {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_measure", "arguments": {"scan": "sub-002", "measure": "FA", "bundle": "AF_left"}}}]},
      {"role": "tool", "content": json.dumps({"scan": "sub-002", "measure": "FA", "bundle": "AF_left", "value": 0.468, "study_mean": 0.491, "study_sd": 0.021})}],
     ("answer", r"0\.4(68|7)", None)),
    ("Run the pipeline on every scan with CSD and tractography.",
     [call("run_pipeline", recon=L("csd"), tractography=lambda v: v is True), call("list_scans")]),
    ("What's a b-value?", call("explain_term", term=contains("b"))),
]

def ask(model, msgs, think):
    body = {"model": model, "messages": msgs, "tools": TOOLS, "stream": False, "options": {"temperature": 0, "num_ctx": 8192}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return r, time.time() - t

def rss():
    out = subprocess.run("ps -eo rss,args | grep -E 'llama-server|ollama runner' | grep -v grep", shell=True, capture_output=True, text=True).stdout
    return max([int(l.split()[0]) for l in out.splitlines()] or [0]) / 1e6

def score(r, exp):
    if isinstance(exp, list):                    # several acceptable first steps
        return max((score(r, e) for e in exp), key=lambda x: x[0])
    m = r.get("message", {})
    calls = m.get("tool_calls") or []
    if exp[0] == "call":
        _, name, want = exp
        if not calls:
            return 0, f"no call; said: {m.get('content', '')[:80]!r}"
        f = calls[0]["function"]
        args = f.get("arguments") or {}
        if isinstance(args, str):
            try: args = json.loads(args)
            except ValueError: return 0, f"bad args {args[:60]}"
        if f["name"] != name:
            return 0, f"wrong tool {f['name']}({args})"
        bad = [k for k, chk in want.items() if k not in args or not chk(args[k])]
        return (0.5, f"args {args}") if bad else (1, "ok")
    _, must, mustnot = exp
    if calls:
        return 0, f"called {calls[0]['function']['name']}"
    txt = m.get("content", "")
    ok = re.search(must, txt, re.I) and not (mustnot and re.search(mustnot, txt, re.I))
    return (1, "ok") if ok else (0, txt[:100])

if __name__ == "__main__":
    model = sys.argv[1]
    ctx = len(sys.argv) > 3 and sys.argv[3] == "ctx"
    if ctx:
        SYSTEM += CONTEXT
    think = {"on": True, "off": False, "none": None}[sys.argv[2] if len(sys.argv) > 2 else "off"]
    ask(model, [{"role": "user", "content": "hi"}], think)       # load
    res = []
    peak = 0
    for q, exp in CASES:
        msgs = [{"role": "system", "content": SYSTEM}] + ([{"role": "user", "content": q}] if isinstance(q, str) else q)
        try:
            r, dt = ask(model, msgs, think)
            s, why = score(r, exp)
            tps = r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9)
        except Exception as e:
            s, why, dt, tps = 0, f"error {e}", 0, 0
        peak = max(peak, rss())
        res.append({"q": q if isinstance(q, str) else q[0]["content"] + " [+tool result]", "score": s, "why": why, "s": round(dt, 1), "tok_s": round(tps, 1)})
        print(f"{s:>3} {dt:6.1f}s {tps:5.1f}t/s  {res[-1]['q'][:60]:60s} {why[:90]}", flush=True)
    summ = {"model": model, "think": sys.argv[2] if len(sys.argv) > 2 else "off", "context": ctx, "score": sum(r["score"] for r in res), "n": len(res),
            "median_s": sorted(r["s"] for r in res)[len(res) // 2], "tok_s": round(sorted(r["tok_s"] for r in res)[len(res) // 2], 1),
            "peak_rss_gb": round(peak, 2), "cases": res}
    print(json.dumps({k: v for k, v in summ.items() if k != "cases"}))
    open(f"res_{model.replace(':', '_').replace('/', '_')}_{summ['think']}{'_ctx' if ctx else ''}.json", "w").write(json.dumps(summ, indent=1))
