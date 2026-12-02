# Part 2: AI Data Science Team

The professor's linked Data Preparation deck, slides 225–226, lists `business-science/ai-data-science-team`. This project uses its actual `EDAToolsAgent`, not a hand-written report labeled as an agent.

## Architecture

Natural-language prompt → local Qwen3 language model → tool-call selection → LangGraph execution → Python EDA tools → tool observations → language-model answer. The dataset is injected into tool state rather than pasted in full into the prompt. Three independent requests per dataset make the user journey easy to inspect.

The model calls `explain_data`, `describe_dataset`, `visualize_missing`, and `generate_sweetviz_report`. The original model messages, tool arguments, tool responses, and unedited answers are preserved under `outputs/agent/`. Tool-generated figures and HTML reports are exported separately when returned by the library.

The language model's interpretation is not automatically authoritative. `docs/AGENT_REVIEW.md` separates verified findings from corrections and limitations. Part 2 uses the training partitions, so agent exploration cannot tune against the Part 1 test labels.

## Reproduce with a local model

Create a separate environment from AutoViML:

```bash
python3.12 -m venv .venv-agent
source .venv-agent/bin/activate
pip install -r requirements-agent.txt
```

Download the CPU build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and [Qwen3-1.7B Q4_K_M](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF). The recorded run used llama.cpp build `b12910`. Keep these downloads outside the Git repository. The language model file is approximately 1.1 GB and is deliberately not bundled.

```bash
python run_local_agent.py \
  --server /absolute/path/to/llama-server \
  --model /absolute/path/to/Qwen3-1.7B-Q4_K_M.gguf
```

The script starts a loopback-only server, waits for health, runs both datasets, and stops the server in a `finally` block. Port 41751 is configurable with `--port`. CPU runtime depends on hardware; allow several minutes per request. The recorded run disables thinking output and uses temperature 0, but CPU/model/runtime changes can still change responses.

## Alternative supported model

`src/agent_workflow.py` also accepts a LangChain model instance. A user with an authorized provider key can pass a compatible model. No paid provider key is needed to inspect or replay the bundled evidence. Never commit a key; do not confuse a ChatGPT subscription with provider API credentials.

## Inspect versus regenerate

`03_agentic_eda.ipynb` has an explicit evidence-reading path and an optional live-run path. Reading saved outputs is labeled as replay, not as a fresh inference. The actual original inference is documented by the trace files and `run_summary.json` for each dataset.

## Scope

This is a single EDA agent that can call multiple tools; it is not a claim of a coordinated multi-agent experiment. The library supports broader teams, but that complexity is unnecessary for this assignment. Local inference keeps this experiment independent of external API credentials. The raw Airbnb data contains names; direct person identifiers are removed before agent analysis.
