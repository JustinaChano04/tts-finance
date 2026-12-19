# tts-finance

tts-finance is a research framework for testing **test-time scaling** on financial reasoning. It measures how much accuracy you gain by spending more inference compute per question (more samples, longer search, more verification) instead of using a bigger model.

## About the framework

For each question, a local LLM reads a table and text from a financial filing and writes a Python program that computes the answer. The framework runs the program in a sandbox. When a run draws several samples per question, it combines their answers by majority vote.

Every run records accuracy, token use, latency, and model calls, so you can compare strategies at different compute budgets. Each failed sample is tagged with its cause, such as a syntax error, a timeout, or a bug in the harness itself.

The framework currently supports:

- The [FinQA dataset paper](https://arxiv.org/abs/2109.00122) benchmark, loaded from the Hugging Face Hub
- Greedy decoding (N=1) and N-sample majority voting
- Local models through Hugging Face Transformers or MLX (Apple Silicon)

Strategies, verifiers, datasets, and model backends can each be replaced independently. For diagrams of the full flow, see the [pipeline overview](docs/pipeline.md).

## Prerequisites

- Python 3.11 or later. macOS ships Python 3.9, so install a newer version with `brew install python@3.12`.
- About 6 GB of free memory for the default 3B model in bf16. A 16 GB Apple Silicon Mac is enough.
- Network access on the first run, to download FinQA and the model weights.

No GPU is required for the tests.

## Quickstart

1. Create and activate a virtual environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the dependencies and the package:

   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. Run the baseline experiment:

   ```bash
   python experiments/run_baseline.py --config configs/baseline.yaml
   ```

The first run downloads FinQA and the model. The run writes one JSON file to `results/`, and prints the metrics when it finishes.

## Running experiments

A config file in `configs/` fully defines a run: model, dataset and subset, prompt, strategy and sample count, and scoring. To isolate one effect, change one setting and keep the rest fixed.

### Running one experiment

```bash
python experiments/run_baseline.py --config configs/baseline.yaml
```

The runner loads the dataset and model, runs the strategy on every question, executes and verifies each generated program, and writes one JSON file. Set `output.run_group` in the config to write it to `results/<run_group>/`; without it, the file goes directly into `results/`. Result file names include a timestamp and a random suffix, so the runner never overwrites an existing file.

### Sweeping the number of samples

To build an accuracy-vs-compute curve:

1. Copy a config once per value of N.
2. Set N=1 with `strategy.name: greedy`, and N = 2, 4, 8, 16 with `strategy.name: sampling` and `strategy.num_samples`.
3. Keep `dataset.max_examples` the same in every config.
4. Give every config the same `output.run_group`.
5. Run each config.

```yaml
strategy:
  name: sampling
  num_samples: 8
```

For complete sweeps, see `configs/validation-20q/` and `configs/validation-200q-matched/`.

### Choosing a model

Set the model in the `model` block of the config:

```yaml
model:
  name: "Qwen/Qwen2.5-3B-Instruct"
  device: "auto"   # mps on Apple Silicon, cuda if available, else cpu
  dtype: "auto"    # bfloat16 on mps/cuda, float32 on cpu
  temperature: 0.7
  max_new_tokens: 512
```

| Situation | Setting |
|---|---|
| Default (16 GB Apple Silicon) | `Qwen/Qwen2.5-3B-Instruct` |
| Out of memory | `Qwen/Qwen2.5-1.5B-Instruct` |
| Larger model on Apple Silicon | `backend: mlx` with a 4-bit build, for example `mlx-community/Qwen2.5-7B-Instruct-4bit`. Requires `pip install mlx-lm`. See `configs/validation-200q-matched/`. |

> [!IMPORTANT]
> The two backends sample differently unless you set `top_p`, `top_k`, and `repetition_penalty` explicitly. Transformers falls back to the model's `generation_config.json` (Qwen2.5 uses `0.8`, `20`, `1.05`); MLX applies none of them. Set all three when you compare runs across backends.

To add another backend, such as vLLM or a hosted API, implement `LLM.generate` in `src/models/`. The strategy and runner code don't change.

### Choosing the prompt, table, and question slice

The `dataset` block controls what the model sees:

| Key | Default | Effect |
|---|---|---|
| `prompt_version` | `v1` | Prompt template from `prompts/finqa/<version>.txt`. See [prompt versions](prompts/README.md). |
| `table_format` | `pipe` | `pipe` renders FinQA's normalized table; `original` renders the table as extracted from the filing. |
| `start_example` | `0` | Number of questions to skip before taking `max_examples`. |
| `max_examples` | all | Number of questions in the run. |

Questions 200–399 of `validation` (`start_example: 200`) are the prompt-development slice. The first 200 are kept as the test set.

### Configuring scoring

The `verifier` block sets how answers are compared. Comparison logic lives in `src/verifiers/matching.py`.

```yaml
verifier:
  timeout_seconds: 5
  tolerance: 0.01            # relative tolerance
  match_mode: percent_scale  # or: strict
```

FinQA stores some percentages as `24.69` and others as `0.935`, so no prompt can match both. The default `percent_scale` mode also accepts an answer that equals the gold value ×100 or ÷100. Use `strict` to require the exact scale.

Each failed sample has an `error_type` (for example `syntax_error`, `timeout`, or `truncated`) and an `error_source` (`model` or `harness`), which separates model mistakes from pipeline bugs.

## Analyzing results

| Tool | Use it to |
|---|---|
| `python experiments/summarize_results.py` | Print a table of every run in `results/`. Add `--write` to refresh the table in `EXPERIMENTS.md`. |
| `python experiments/categorize_failures.py results/<group>/<file>.json` | Sort every wrong answer in one run into a failure category, such as `vote_lost` or `wrong_operands`. Add `--csv out.csv` to save them. |
| `analysis/initial_analysis.ipynb` | Plot accuracy against N and against total tokens for one run group. |

The initial notebook reads the run group named in its `RUN_GROUP` variable, which needs at least two result files. It also lists:

- N=1 failures that N=8 fixes
- Questions where every sample failed
- Samples that disagreed
- Cases where execution caught a stated-but-wrong answer

The other notebooks in `analysis/` each cover one run group. [EXPERIMENTS.md](EXPERIMENTS.md) records what each run group tested and found.

## Testing

```bash
pytest tests/ -v                      # full suite
pytest tests/ -v -k "not finqa_task"  # skip the test that needs network access
```

Only `test_finqa_task.py` downloads data (a few FinQA examples from the Hub). Every other test runs offline with a scripted fake `LLM`.

## Project layout

```text
config.yaml -> runner.py -> model -> task -> strategy -> verifier -> evaluator -> results/*.json
```

```text
src/
├── models/        LLM interface + backends (local_llm.py: Transformers, mlx_llm.py: MLX)
├── tasks/         Task interface + FinQA loader
├── strategies/    greedy.py (N=1), sampling.py (N samples + majority vote)
├── verifiers/     sandboxed execution (python_executor.py), answer comparison (matching.py)
├── evaluation/    metrics.py, evaluator.py, diagnostics.py (failure tagging)
└── runner.py      wires config -> model -> task -> strategy -> results
configs/           experiment configs (baseline.yaml + one folder per run group)
prompts/           prompt templates, one file per version
experiments/       run_baseline.py (entrypoint), summarize_results.py, categorize_failures.py
analysis/          notebooks that read results/
docs/              pipeline diagrams
tests/             pytest suite
```

Each part can be replaced on its own:

| To add a new... | Implement |
|---|---|
| Strategy (best-of-N, search, adaptive compute) | `InferenceStrategy.run` |
| Verifier | `Verifier.verify` |
| Dataset | `Task.load` and `Task.build_prompt` |
| Model backend | `LLM.generate` |

The evaluator only consumes `InferenceResult` objects and never knows which strategy produced them.

## About the FinQA data

`FinQATask` loads [the `wujian123/finqa` mirror on Hugging Face](https://huggingface.co/datasets/wujian123/finqa). It's a Parquet copy of the original FinQA release with the paper's schema (`pre_text`, `post_text`, `table`, `qa.program`, `qa.exe_ans`). The original `dreamerdeo/finqa` and `ibm-research/finqa` repos use a dataset-script loader that current `datasets` versions refuse to run; the mirror avoids that without changing the data.

The data is cached to `~/.cache/huggingface` on first use. You don't need to download it manually.

## Security

`PythonExecutorVerifier` runs model-generated code in a separate subprocess with:

- An empty environment and restricted builtins
- No imports except `math`, and no `open`, `eval`, or `exec`
- A wall-clock timeout
- CPU and memory limits (POSIX only)

> [!WARNING]
> This is defense-in-depth for a research prototype, not a hardened sandbox. Don't run it on adversarial input without further isolation, such as a container or VM. For details, see the docstring in `src/verifiers/python_executor.py`.

## Further reading

- [Pipeline overview](docs/pipeline.md): diagrams of one run, one sample, and the vote
- [Experiment log](EXPERIMENTS.md): every run group, its question, and its finding
- [Prompt versions](prompts/README.md): what changed in each prompt template
- [Agent guide](AGENTS.md): codebase map and cross-file contracts for coding agents
