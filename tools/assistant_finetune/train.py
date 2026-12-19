"""LoRA fine-tuning of a small model on dmriplat tool calls (CPU)."""
import json, sys, time, random, math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

BASE, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2400
EPOCHS = float(sys.argv[4]) if len(sys.argv) > 4 else 1
torch.set_num_threads(2)
TOOLS_IN_PROMPT = None   # the fine-tuned model learns the tools: the prompt does not carry their schema
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="sdpa")

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "input_linear", "output_linear"]))
model.print_trainable_parameters()


def target_message(t):
    if "tool" in t:
        return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": t["tool"], "arguments": t["args"]}}]}
    return {"role": "assistant", "content": t["text"]}


def encode(ex):
    sysmsg = {"role": "system", "content": bench.SYSTEM + ex["context"]}
    prompt = tok.apply_chat_template([sysmsg] + ex["messages"], tools=TOOLS_IN_PROMPT, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template([sysmsg] + ex["messages"] + [target_message(ex["target"])], tools=TOOLS_IN_PROMPT, tokenize=False)
    assert full.startswith(prompt), "template prefix mismatch"
    p = tok(prompt, add_special_tokens=False).input_ids
    f = tok(full, add_special_tokens=False).input_ids
    labels = [-100] * len(p) + f[len(p):]
    return torch.tensor([f]), torch.tensor([labels])


data = json.load(open("train.json"))[:N]
steps = int(len(data) * EPOCHS)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
ACC = 8
sched = lambda s: min(1.0, s / 20) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps // ACC))))  # noqa: E731
rng = random.Random(0)
order = [i for _ in range(math.ceil(EPOCHS)) for i in rng.sample(range(len(data)), len(data))][:steps]
model.train()
t0, run = time.time(), 0.0
for k, i in enumerate(order):
    ids, labels = encode(data[i])
    nresp = int((labels[0] != -100).sum())
    logits = model(input_ids=ids, logits_to_keep=nresp + 1).logits[0, :-1]
    loss = torch.nn.functional.cross_entropy(logits.float(), labels[0, -nresp:]) / ACC
    loss.backward()
    run += loss.item() * ACC
    if (k + 1) % ACC == 0:
        for g in opt.param_groups:
            g["lr"] = 2e-4 * sched((k + 1) // ACC)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
    if (k + 1) % int(sys.argv[5] if len(sys.argv) > 5 else 40) == 0:
        el = time.time() - t0
        print(f"{k + 1}/{steps} loss {run / int(sys.argv[5] if len(sys.argv) > 5 else 40):.4f}  {el / (k + 1):.2f} s/example  eta {el / (k + 1) * (steps - k - 1) / 60:.0f} min", flush=True)
        run = 0.0
model = model.merge_and_unload()
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("saved", OUT, f"{(time.time() - t0) / 60:.1f} min")
