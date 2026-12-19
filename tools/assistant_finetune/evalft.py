"""Evaluate a model on the held-out dmriplat requests (test.json) and the 16 benchmark cases.

backend hf:<path>[:tools]   a local transformers model (fine-tuned: no tool schema in the prompt)
backend ollama:<name>       an Ollama model, tool schema in the prompt (as in bench.py)"""
import json, re, sys, time, urllib.request
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

spec = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else "both"
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6


def norm(v):
    if isinstance(v, str):
        return v.strip().lower().replace(" ", "_")
    if isinstance(v, list):
        return sorted(norm(x) for x in v)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


if spec.startswith("hf:"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parts = spec[3:].split(":")
    path, with_tools = parts[0], len(parts) > 1 and parts[1] == "tools"
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()

    def run(msgs):
        p = tok.apply_chat_template(msgs, tools=bench.TOOLS if with_tools else None, tokenize=False, add_generation_prompt=True)
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids
        t = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        calls = []
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.S):
            try:
                d = json.loads(m.group(1))
                calls.append({"function": {"name": d.get("name"), "arguments": d.get("arguments", {})}})
            except ValueError:
                calls.append({"function": {"name": "?", "arguments": {}}})
        if not calls and "<tool_call>" in txt:
            calls = [{"function": {"name": "?", "arguments": {}}}]
        content = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", txt, flags=re.S).strip()
        return {"message": {"content": content, "tool_calls": calls}}, time.time() - t, out.shape[1] - ids.shape[1]
else:
    name = spec.split(":", 1)[1]

    def run(msgs):
        for attempt in range(2):
            try:
                r, dt = bench.ask(name, msgs, False)
                return r, dt, r.get("eval_count", 0)
            except Exception as e:  # a crashed runner: retried once, then counted as wrong
                err = str(e)
                time.sleep(3)
        return {"message": {"content": "ERROR " + err, "tool_calls": []}, "error": True}, 0.0, 0


def score_test(r, tgt, ex):
    m = r["message"]
    calls = m.get("tool_calls") or []
    if "tool" in tgt:
        if not calls:
            return 0, 0, "no call: " + m.get("content", "")[:60]
        f = calls[0]["function"]
        a = f.get("arguments") or {}
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                return 0, 0, "bad args"
        if f.get("name") != tgt["tool"]:
            return 0, 0, f"wrong tool {f.get('name')}"
        sub = all(k in a and norm(a[k]) == norm(v) for k, v in tgt["args"].items())
        exact = sub and set(a) - set(tgt["args"]) <= {k for k, v in a.items() if v in (None, "", [], False)}
        return int(sub), int(exact), "" if exact else f"args {a} vs {tgt['args']}"
    txt = m.get("content", "")
    if calls:
        return 0, 0, f"called {calls[0]['function'].get('name')}"
    last = ex["messages"][-1]
    if last["role"] == "tool":                       # must carry the tool result's key facts
        res = json.loads(last["content"])
        keys = [str(res[k]) for k in ("value", "study_mean") if k in res] + list(res.get("scans", []))[:4]
        if "reasons" in res:
            keys.append(res["scan"])
        ok = all(k in txt for k in keys)
        return int(ok), int(ok), "" if ok else f"missing {[k for k in keys if k not in txt]}: {txt[:80]}"
    return 1, 1, ""                                  # refusal / question: no tool call


res = {"spec": spec}
if which in ("both", "test"):
    data = json.load(open("test.json"))[:limit]
    tot = [0, 0]
    times, bad = [], []
    by = {}
    for ex in data:
        msgs = [{"role": "system", "content": bench.SYSTEM + ex["context"]}] + ex["messages"]
        r, dt, n = run(msgs)
        s1, s2, why = score_test(r, ex["target"], ex)
        tot[0] += s1
        tot[1] += s2
        times.append(dt)
        k = ex["target"].get("tool", "text")
        by.setdefault(k, [0, 0])
        by[k][0] += s2
        by[k][1] += 1
        if s2 < 1:
            bad.append((ex["messages"][-1]["content"][:70] if ex["messages"][-1]["role"] != "tool" else "[tool result]", why))
    times.sort()
    res["test"] = {"n": len(data), "correct": tot[0], "exact": tot[1], "median_s": round(times[len(times) // 2], 2),
                   "by_tool": by, "errors": bad[:40]}
    print(json.dumps({k: v for k, v in res["test"].items() if k != "errors"}), flush=True)
    for b in bad[:15]:
        print("  ", b)
if which in ("both", "bench"):
    sc, times = 0, []
    for q, exp in bench.CASES:
        msgs = [{"role": "system", "content": bench.SYSTEM + bench.CONTEXT}] + ([{"role": "user", "content": q}] if isinstance(q, str) else q)
        r, dt, n = run(msgs)
        s, why = bench.score(r, exp)
        sc += s
        times.append(dt)
        print(f"  {s:>3} {dt:5.1f}s {(q if isinstance(q, str) else '[tool result]')[:55]:55s} {why[:70]}")
    times.sort()
    res["bench"] = {"score": sc, "n": len(bench.CASES), "median_s": round(times[len(times) // 2], 2)}
    print(json.dumps(res["bench"]))
json.dump(res, open("eval_" + re.sub(r"[^A-Za-z0-9]+", "_", spec) + ".json", "w"), indent=1, ensure_ascii=False)
