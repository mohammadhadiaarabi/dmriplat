# Fine-tuning a small model for the dmriplat assistant

The assistant (`dmriplat.assistant`, the **Ask** button in the GUI) runs dmriplat's own small model
with ONNX Runtime. These scripts train that model only on dmriplat's own job — understanding a request and calling the right dmriplat tool — and test it. Retrain whenever
the assistant's tools (`TOOLS` in `src/dmriplat/assistant.py`) change: the scripts import them.

| file | does |
|---|---|
| `gen.py` | generates training requests (`train.json`) and held-out requests worded differently (`test.json`): English (French and Persian templates can be switched on); varied study contexts; refusals, clarifying questions, answers that must repeat tool results |
| `train.py` | LoRA fine-tuning on CPU (`python train.py BASE_DIR OUT_DIR [N] [EPOCHS]`); the tool schema is *not* put in the prompt (the model learns the tools), so prompts are ~240 tokens instead of ~1150 |
| `evalft.py` | scores a model on `test.json` and on the 16 typical requests: `hf:<dir>` (transformers) or `onnx:<packaged folder>` (as dmriplat runs it) |
| `bench.py` | the 16 typical requests and their scoring |
| `export_onnx.py` | packages a fine-tuned model as dmriplat's built-in model: ONNX with a key/value cache, 8-bit weights (4-bit embedding), tokenizer, config (`python export_onnx.py ft_granite350m dmriplat-assistant --zip`; then `dmri-models install assistant --from dmriplat-assistant.zip`) |

```bash
pip install torch transformers peft accelerate      # CPU is enough for a 350M model
python gen.py                                        # train.json, test.json
python train.py ibm-granite/granite-4.0-350m ft_granite350m 3000 1
python evalft.py hf:ft_granite350m                   # held-out requests + benchmark
python export_onnx.py ft_granite350m dmriplat-assistant --zip   # the built-in model
python evalft.py onnx:dmriplat-assistant             # test the packaged model as dmriplat runs it
```

Results (8 GB machine, 2 CPU cores, no GPU; "correct" = right tool with the right arguments, or no
tool for refusals and questions):

| model | held-out, round-1 test (English, 265) | held-out, round-3 test (English, 298) | 16 typical | per answer |
|---|---|---|---|---|
| round 2, packaged (8-bit) (`dmriplat-assistant-1`, dmriplat 0.31) | 245 (92 %) | 280 (94 %) | 16 | 1.4 s |
| round 3 (English-only data), packaged | 230 (87 %) | 274 (92 %) | 15 | 1.4 s |
| round 1, full precision (all languages, 293) | 257 / 293 (88 %) | – | 16 | 2.6 s |
| Granite 4 350M, not fine-tuned (all languages, 293) | 98 / 293 (33 %) | – | 9 | 4.6 s |

**Round 4 — shipped (`dmriplat-assistant-2`, dmriplat 0.32).** Trained further from round 2 on 3,000
examples, 60 % of them new (`ROUND4=0.6 python gen.py`): many more wordings of a value request
("how much", "what's", "give me", "mean"/"average", "this subject" with the selected scan named
after the question as dmriplat does, typos, lowercase), bundles with and without a side, requests to
analyse without preprocessing, AutoTrack's bundle names (`Association_ArcuateFasciculusL`…, alone or
beside TractSeg's) and the ~75 terms of `src/dmriplat/terms.py`. 134 min on 2 CPU cores.

| test | round 2 | round 4 |
|---|---|---|
| round-3 test (298, old wordings) | 280 (94 %) packaged | 291 (98 %) full precision |
| round-4 test (400, new held-out wordings, AutoTrack, terms) | – | 392 (98 %) full precision; 147 / 150 packaged |
| 30 real questions (from use on a real workspace, plus AutoTrack and terms) | 17 (57 %) full precision | 28 full precision; 29 (97 %) packaged |

The real questions are scored on the model alone; inside dmriplat, the checks in `assistant.py`
(`repair`, `bundle_in_question`, `resolve_bundle`) fix the remaining ones (a made-up AutoTrack prefix,
a measure not named).

Round 3 (English only, more clarifying-question and wording examples) did not beat round 2:
differences of a few per cent are within what separate training runs give. Remaining errors are
mostly measure/bundle mix-ups in unusual word orders ("Tell me X's CC axial diffusivity value"),
requests to export phrased as questions, and "Can I see X's map?" read as a value look-up.

Rounds 1 and 2 were trained with English, French and Persian requests, round 3 with English only
(the scripts' default; the GUI is in English). The held-out requests come from the same generator as the training requests (different wording),
which favours the tuned model; real users' questions are the better test.

The base model is Apache 2.0 (IBM Granite 4); keep any replacement under a licence that allows
redistribution with dmriplat.

To publish a new model: split `model.onnx` in two (`split -n 2`), zip each piece (the first with
`tokenizer.json`, `config.json`, `README.txt`), attach both to a release, and update `RELEASE` and
`ASSISTANT_FILES` (names and SHA-256) in `src/dmriplat/assistant_local.py`.

The packaged model runs inside dmriplat with ONNX Runtime (`dmriplat.assistant_local`); no model
server is needed. Quantization was checked on 60 held-out requests: full precision 56, 8-bit with
4-bit embedding 55 (0.46 GB, 1.4 s per answer), 4-bit everywhere 28 (rejected).
