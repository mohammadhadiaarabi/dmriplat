"""Package a fine-tuned Granite 4 350M as dmriplat's built-in assistant model (ONNX, 8-bit).

A small re-implementation of the forward pass (embedding × multiplier, RMSNorm, RoPE attention
with grouped KV heads and Granite's attention multiplier, gated SiLU MLP, residual multiplier,
tied head / logits scaling), checked against transformers (max |logit difference| ~5e-5),
exported with a key/value cache (opset 21), then quantized with ONNX Runtime's MatMulNBits:
8-bit block-32 weights for every matrix product and 4-bit for the embedding lookup (4-bit
everywhere halved the accuracy; this keeps it within one request in 60 of the full model).

    python export_onnx.py MODEL_DIR OUT_FOLDER        # → OUT_FOLDER/{model.onnx, tokenizer.json, config.json, README.txt}
    python export_onnx.py MODEL_DIR OUT_FOLDER --zip  # and OUT_FOLDER.zip, for dmri-models install assistant --from
"""
import json, os, sys
import torch, torch.nn as nn


class Granite(nn.Module):
    def __init__(self, cfg, sd):
        super().__init__()
        self.c = cfg
        self.L, self.H, self.KV = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.D = cfg["hidden_size"] // self.H
        self.p = nn.ParameterDict({k.replace(".", "__"): nn.Parameter(v.float(), requires_grad=False) for k, v in sd.items()})
        theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, self.D, 2).float() / self.D)), persistent=False)

    def w(self, k):
        return self.p[k.replace(".", "__")]

    def rms(self, x, k):
        v = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(v + self.c["rms_norm_eps"]) * self.w(k)

    def forward(self, input_ids, past_k, past_v):
        c = self.c
        T = input_ids.shape[1]
        P = past_k.shape[3]
        x = self.w("model.embed_tokens.weight")[input_ids] * c["embedding_multiplier"]
        pos = torch.arange(T, dtype=torch.float32) + P
        fr = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]

        def rope(t):
            t1, t2 = t[..., : self.D // 2], t[..., self.D // 2:]
            return t * cos + torch.cat([-t2, t1], -1) * sin
        idx_q = torch.arange(T)[:, None] + P
        idx_k = torch.arange(P + T)[None, :]
        mask = torch.where(idx_k <= idx_q, 0.0, float("-inf"))
        nk, nv = [], []
        for i in range(self.L):
            pre = f"model.layers.{i}."
            h = self.rms(x, pre + "input_layernorm.weight")
            q = (h @ self.w(pre + "self_attn.q_proj.weight").T).view(1, T, self.H, self.D).transpose(1, 2)
            k = (h @ self.w(pre + "self_attn.k_proj.weight").T).view(1, T, self.KV, self.D).transpose(1, 2)
            v = (h @ self.w(pre + "self_attn.v_proj.weight").T).view(1, T, self.KV, self.D).transpose(1, 2)
            q, k = rope(q), rope(k)
            k = torch.cat([past_k[i], k], 2)
            v = torch.cat([past_v[i], v], 2)
            nk.append(k)
            nv.append(v)
            rep = self.H // self.KV
            kk = k.repeat_interleave(rep, 1)
            vv = v.repeat_interleave(rep, 1)
            att = (q @ kk.transpose(-1, -2)) * c["attention_multiplier"] + mask
            o = (att.softmax(-1) @ vv).transpose(1, 2).reshape(1, T, self.H * self.D)
            x = x + (o @ self.w(pre + "self_attn.o_proj.weight").T) * c["residual_multiplier"]
            h = self.rms(x, pre + "post_attention_layernorm.weight")
            g = h @ self.w(pre + "shared_mlp.input_linear.weight").T
            a, b = g.chunk(2, -1)
            x = x + ((nn.functional.silu(a) * b) @ self.w(pre + "shared_mlp.output_linear.weight").T) * c["residual_multiplier"]
        x = self.rms(x[:, -1:], "model.norm.weight")
        logits = (x @ self.w("model.embed_tokens.weight").T) / c["logits_scaling"]
        return logits[:, -1], torch.stack(nk), torch.stack(nv)


def load(path):
    from safetensors.torch import load_file
    cfg = json.load(open(f"{path}/config.json"))
    return Granite(cfg, load_file(f"{path}/model.safetensors")).eval()


def quantize(src, dst):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    q = MatMulNBitsQuantizer(onnx.load(src), bits=8, block_size=32, is_symmetric=True, accuracy_level=4,
                             op_types_to_quantize=("MatMul",), quant_axes=(("MatMul", 0),))
    q.process()
    q2 = MatMulNBitsQuantizer(q.model.model, bits=4, block_size=32, is_symmetric=True,
                              op_types_to_quantize=("Gather",), quant_axes=(("Gather", 1),))
    q2.process()
    q2.model.save_model_to_file(dst, use_external_data_format=False)


def package(path, folder, make_zip=False):
    import os, shutil, tempfile
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(tempfile.mkdtemp(), "fp32.onnx")
    m = load(path)
    e = torch.zeros(m.L, 1, m.KV, 0, m.D)
    ids = torch.tensor([[100257, 31, 3, 900, 1234, 77, 5000, 12, 9]])
    torch.onnx.export(m, (ids, e, e), tmp, input_names=["input_ids", "past_k", "past_v"],
                      output_names=["logits", "present_k", "present_v"],
                      dynamic_axes={"input_ids": {1: "T"}, "past_k": {3: "P"}, "past_v": {3: "P"},
                                    "present_k": {3: "PT"}, "present_v": {3: "PT"}}, opset_version=21, dynamo=False)
    del m
    quantize(tmp, os.path.join(folder, "model.onnx"))
    os.remove(tmp)
    shutil.copy2(os.path.join(path, "tokenizer.json"), folder)
    cfg = json.load(open(os.path.join(path, "config.json")))
    json.dump({"num_hidden_layers": cfg["num_hidden_layers"], "num_key_value_heads": cfg["num_key_value_heads"],
               "head_dim": cfg["hidden_size"] // cfg["num_attention_heads"], "eos_token_id": cfg["eos_token_id"],
               "base_model": "ibm-granite/granite-4.0-350m", "license": "Apache-2.0",
               "fine_tuned_for": "dmriplat assistant tools (tools/assistant_finetune)",
               "model_version": int(os.environ.get("MODEL_VERSION", "2"))},
              open(os.path.join(folder, "config.json"), "w"), indent=1)
    open(os.path.join(folder, "README.txt"), "w").write(
        "dmriplat assistant model: IBM Granite 4.0 350M (Apache License 2.0, (c) IBM), fine-tuned with LoRA on\n"
        "generated dmriplat tool-calling requests (tools/assistant_finetune in the dmriplat repository), exported\n"
        "to ONNX with 8-bit weights. Install: dmri-models install assistant --from <this folder or zip>.\n")
    if make_zip:
        shutil.make_archive(folder, "zip", folder)
    return folder


if __name__ == "__main__" and len(sys.argv) > 2 and not sys.argv[2].endswith(".onnx"):
    print(package(sys.argv[1], sys.argv[2], "--zip" in sys.argv))
    sys.exit(0)

if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    m = load(path)
    L, KV, D = m.L, m.KV, m.D
    e = torch.zeros(L, 1, KV, 0, D)
    ids = torch.tensor([[100257, 31, 3, 900, 1234, 77, 5000, 12, 9]])
    if "--no-check" in sys.argv:
        torch.onnx.export(m, (ids, e, e), out, input_names=["input_ids", "past_k", "past_v"],
                          output_names=["logits", "present_k", "present_v"],
                          dynamic_axes={"input_ids": {1: "T"}, "past_k": {3: "P"}, "past_v": {3: "P"},
                                        "present_k": {3: "PT"}, "present_v": {3: "PT"}},
                          opset_version=21, dynamo=False, external_data=False)
        print("exported", out)
        sys.exit(0)
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    ids = torch.tensor([[100257, 31, 3, 900, 1234, 77, 5000, 12, 9]])
    L, KV, D = m.L, m.KV, m.D
    e = torch.zeros(L, 1, KV, 0, D)
    with torch.no_grad():
        lo, k, v = m(ids, e, e)
        r = ref(ids).logits[0, -1]
        print("full prompt: max |diff| vs transformers", float((lo[0] - r).abs().max()), "logit range", float(r.abs().max()))
        lo2, _, _ = m(ids[:, -1:], k[:, :, :, :-1], v[:, :, :, :-1])
        print("cached step: max |diff|", float((lo2[0] - r).abs().max()))
    torch.onnx.export(m, (ids, e, e), out, input_names=["input_ids", "past_k", "past_v"],
                      output_names=["logits", "present_k", "present_v"],
                      dynamic_axes={"input_ids": {1: "T"}, "past_k": {3: "P"}, "past_v": {3: "P"},
                                    "present_k": {3: "PT"}, "present_v": {3: "PT"}},
                      opset_version=21, dynamo=False, external_data=False)
    print("exported", out)
