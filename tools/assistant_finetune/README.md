# Fine-tuning a small model for the dmriplat assistant

The assistant (`dmriplat.assistant`, the **Ask** button in the GUI) works with any model served by
Ollama or an OpenAI-compatible server. These scripts train a *small* model only on dmriplat's own
job — understanding a request and calling the right dmriplat tool — and test it. Retrain whenever
the assistant's tools (`TOOLS` in `src/dmriplat/assistant.py`) change: the scripts import them.

| file | does |
|---|---|
| `gen.py` | generates training requests (`train.json`) and held-out requests worded differently (`test.json`): English (French and Persian templates can be switched on); varied study contexts; refusals, clarifying questions, answers that must repeat tool results |
| `train.py` | LoRA fine-tuning on CPU (`python train.py BASE_DIR OUT_DIR [N] [EPOCHS]`); the tool schema is *not* put in the prompt (the model learns the tools), so prompts are ~240 tokens instead of ~1150 |
| `evalft.py` | scores a model on `test.json` and on the 16 benchmark requests: `hf:<dir>` (transformers) or `ollama:<name>` |
| `bench.py` | the 16-request benchmark through Ollama, with tool calling |

```bash
pip install torch transformers peft accelerate      # CPU is enough for a 350M model
python gen.py                                        # train.json, test.json
python train.py ibm-granite/granite-4.0-350m ft_granite350m 3000 1
python evalft.py hf:ft_granite350m                   # held-out requests + benchmark
python evalft.py ollama:gemma4:e2b test              # a general model, for comparison
```

Results so far (8 GB machine, 2 CPU cores, no GPU):

| model | held-out requests (293) | benchmark (16) | typical reply |
|---|---|---|---|
| Granite 4 350M fine-tuned, 2nd round (3,000 requests, 88 min) | 274 (94 %) | 16 | 2.4 s |
| Granite 4 350M fine-tuned, 1st round (2,400 requests, 78 min) | 257 (88 %) | 16 | 2.6 s |
| Gemma 4 E2B (not tuned) | 202 (69 %) | 15.5 | 6.5 s |
| Granite 4 350M (not tuned) | 98 (33 %) | 9 | 4.6 s |

Both fine-tuned rounds were trained with English, French and Persian requests; the scripts now
generate English only (the GUI is in English). The held-out requests come from the same generator as the training requests (different wording),
which favours the tuned model; real users' questions are the better test.

Only Apache-2.0 (or similarly open) base models are used: Granite 4 (IBM) and Qwen3 are Apache 2.0;
FunctionGemma is under Google's Gemma terms.

To use a fine-tuned model in the GUI it must be served (e.g. converted to GGUF with llama.cpp's
`convert_hf_to_gguf.py` and imported into Ollama with a Modelfile), then selected in the assistant's
settings with "send the list of tools" unticked.
