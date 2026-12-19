# tts-finance agent guide

This guide maps the codebase for coding agents: where things live, how the parts connect, and the contracts that span more than one file. For motivation, installation, and how to run experiments, see `README.md`.

## Purpose

tts-finance tests whether **test-time scaling** (more inference compute per question: more samples, longer search, more verification) improves financial reasoning accuracy more cheaply than a bigger model. The first experiment runs a local LLM on [the FinQA benchmark](https://arxiv.org/abs/2109.00122). The model writes a Python program per question, the program is executed, and the answers from N independent samples are combined by majority vote (N = 1, 2, 4, 8, 16).

## Layout

```text
src/
├── models/{local_llm,mlx_llm}.py                 # LLM interface + Transformers / MLX (Apple Silicon) backends
├── tasks/{base,finqa}.py                         # Task interface, FinancialQuestion, FinQA loader
├── strategies/{base,greedy,sampling}.py          # InferenceStrategy interface, N=1 / N samples + vote
├── verifiers/{base,python_executor,matching}.py  # Verifier interface, sandboxed execution, answer comparison
├── evaluation/{metrics,evaluator,diagnostics}.py # strategy-agnostic metrics + failure tagging
└── runner.py                                     # config -> model -> task -> strategy -> results

configs/baseline.yaml                # single-run config (model/dataset/strategy/verifier/output)
configs/<run_group>/                 # one folder of configs per sweep
prompts/finqa/<version>.txt          # prompt templates; changelog in prompts/README.md
experiments/run_baseline.py          # CLI entrypoint
experiments/summarize_results.py     # markdown table of every run in results/
experiments/categorize_failures.py   # sorts wrong answers in one results file into failure categories
EXPERIMENTS.md                       # hand-written log: what each run group tested and found
docs/pipeline.md                     # Mermaid diagrams of the pipeline; update when the flow changes
results/<run_group>/                 # one JSON file per run (gitignored); v0-legacy/ = pre-attribution runs
analysis/initial_analysis.ipynb      # plots accuracy vs. compute for one run group
analysis/analysis_*.ipynb            # one notebook per later run group
tests/                               # pytest suite, no GPU required
data/                                # empty placeholder; see "Where the data lives"
```

### Extension points

The architecture has four seams. Each is an abstract base class with one method to implement:

| To add a new... | Implement | In |
|---|---|---|
| Strategy | `InferenceStrategy.run` | `strategies/` |
| Verifier | `Verifier.verify` | `verifiers/` |
| Dataset | `Task.load` + `Task.build_prompt` | `tasks/` |
| Model backend | `LLM.generate` | `models/` |

Register new datasets and strategies in the `build_task()` and `build_strategy()` dispatchers in `runner.py`. `Evaluator` only consumes `InferenceResult` objects and doesn't know which strategy produced them. Don't couple these layers to each other's internals.

## Where the data lives

`FinQATask.load()` (`src/tasks/finqa.py`) streams `wujian123/finqa` from the Hugging Face Hub and caches it to `~/.cache/huggingface` on first use. **There is no local copy in `data/`** (it holds only `.gitkeep`). To inspect real rows, run `FinQATask(split="validation", max_examples=3).load()` instead of looking for a file.

The dataset is a Parquet **mirror** of the original FinQA release. The original `dreamerdeo/finqa` and `ibm-research/finqa` repos rely on a Hugging Face dataset-script loader that current `datasets` versions refuse to execute. The row schema (`pre_text`, `post_text`, `table`, `qa.program`, `qa.exe_ans`) matches the paper.

**Two table versions.** `table` is FinQA's normalized grid: lowercased, commas removed, multi-row headers merged, and "—" garbled to the number `2014`. `table_ori` is the table as extracted from the filing. `dataset.table_format` picks which one goes into the prompt: `pipe` (default, uses `table`) or `original` (uses `table_ori` via `_format_original_table`). `FinancialQuestion.table` holds whichever version was loaded.

**Gold labels mix percent scales.** `_parse_gold_answer` prefers `qa["exe_ans"]`, the output of the executed gold program. FinQA is inconsistent about percentages: `24.69%` is stored as `24.69`, but `93.5%` is stored as `0.935`. No prompt instruction can make the model match both, so scoring defaults to `match_mode: percent_scale` (see [Answer comparison](#answer-comparison)). `exe_ans` occasionally disagrees with the human `answer` text (for example `19.2` vs. `18.6`); `exe_ans` is treated as ground truth.

The only data this repo generates is `results/**/*.json`, one file per run. See [Results file shape](#results-file-shape).

## The generate → parse → verify contract

The prompt template `prompts/finqa/<version>.txt` fixes the model's output format: `REASONING:`, then `CODE:` followed by a fenced ` ```python ` block, then `ANSWER:`. `tasks/finqa.py` loads the template named by `dataset.prompt_version`.

`strategies/base.py::parse_model_response` parses that exact shape with regexes. Code comes from the first fenced block *after* `CODE:`, with any language tag stripped. The parser is deliberately lenient: it returns `None` for any section it can't find instead of raising, because malformed output is an expected, analysis-relevant outcome. **Changing the template without updating the parser regexes, or the reverse, breaks parsing silently.**

The extracted code must assign its result to a variable named exactly `answer`. The execution wrapper in `verifiers/python_executor.py` enforces this, not the parser, so the contract spans two files. One leniency: if `answer` is never assigned and the code ends in a bare expression (notebook style), that expression is used and the sample is flagged `verification.recovered_from_expression`.

The prompt's "Rules for the code" (decimals for percentages, keep table units, only `import math`) are enforced or scored elsewhere. Keep them in sync with the executor's allowed subset.

### Error attribution

Every failed sample carries `verification.error_type` and `verification.error_source` (`model` or `harness`):

| `error_type` | Meaning |
|---|---|
| `no_code` | No fenced code block after `CODE:` |
| `truncated` | Generation was cut off (`GenerationResult.truncated` or an unclosed fence); decided in `strategies/base.py::generate_and_verify` |
| `syntax_error` | Code failed `ast.parse` |
| `safety_reject` | Code failed the static safety check |
| `runtime_error` | Code raised an exception |
| `timeout` | Wall-clock or CPU limit hit |
| `no_answer_var` | `answer` never assigned and no bare final expression |
| `non_numeric` | `answer` is not a finite number |
| `harness_error` | Our pipeline failed, not the model (`error_source: harness`) |

When you add a failure path, give it an `error_type`, not only a message string. `evaluation/diagnostics.py` tags samples from `error_type`.

## Verifier security model

`PythonExecutorVerifier` (`src/verifiers/python_executor.py`) is **defense-in-depth for a research prototype, not a hardened sandbox**:

1. A static AST check (`check_code_safety`) rejects imports other than `math`, dunder attribute access, dunder names other than `__name__`, and calls to `open`, `eval`, `exec`, `compile`, `__import__`, and `input`.
2. Execution runs in a separate subprocess (`python -I -S`, `env={}`, restricted `__builtins__` whose `__import__` only returns `math`, wall-clock timeout). The result comes back through a file in the temp directory, not stdout, so the solution's own `print` calls can't corrupt it.
3. On POSIX only, `resource.setrlimit` also caps CPU time (5 s) and address space (512 MB).

It does not stop all resource exhaustion (for example, a fork bomb where `RLIMIT_NPROC` isn't enforced), and it relies on the AST check instead of OS-level blocking. **Don't point it at adversarial input without further isolation (a container or VM).** If you change the safety checks, update the module docstring.

### Answer comparison

All answer comparison lives in `verifiers/matching.py`:

- `within_tolerance`: relative tolerance, `tolerance * max(abs(gold), 1e-4)`. The floor only matters when gold is exactly 0.
- `matches_gold`: `match_mode` is `strict` or `percent_scale`. `percent_scale` also accepts gold ×100 or ÷100, but never unit factors such as ×1000.
- `vote_groups`: clusters answers for majority voting.

The verifier, `majority_vote`, and `evaluation/diagnostics.py` all use this module. Strategies score an aggregated answer with `Verifier.matches` and vote with `Verifier.match_mode`, so they inherit the configured mode.

`vote_groups` details:

- Clustering is one greedy pass over sorted values, not true agglomerative clustering, so a chain of near-equal values can merge transitively.
- In `percent_scale` mode, clusters 100× apart are then merged.
- A group's value comes from its largest cluster, never a mean across scales.
- Ties between equally large groups go to the earliest-sampled group, not the smallest value.

## Results file shape

Each run writes `results/<run_group>/<experiment_id>.json`. `output.run_group` sets the folder; if it's omitted, the file goes directly in `results/`. Files are never overwritten because `experiment_id` ends in a random suffix.

```json
{
  "experiment_id": "sampling_n4_20261015_215144_b6d469", "run_group": "validation-20q",
  "timestamp": "...", "model": "...", "dataset": "finqa:validation",
  "strategy": "sampling", "num_samples": 4, "temperature": 0.7, "max_new_tokens": 512,
  "prompt_version": "v1", "table_format": "pipe", "backend": "transformers",
  "top_p": null, "top_k": null, "repetition_penalty": null,
  "verifier": {"timeout_seconds": 5.0, "tolerance": 0.01, "match_mode": "percent_scale"},
  "metrics": {"accuracy": 0.0, "average_tokens": 0.0, "average_latency": 0.0, "average_model_calls": 0.0, "num_examples": 0,
              "diagnostics": {"accuracy_strict": 0.0, "accuracy_percent_scale": 0.0, "pass_at_n": 0.0, "sample_accuracy": 0.0,
                              "harness_error_samples": 0, "failed_but_stated_correct": 0, "sample_tags": {}, "question_tags": {}}},
  "examples": [ /* one InferenceResult per question, serialized with dataclasses.asdict() */ ]
}
```

`null` sampler values mean the backend default (see [Working in this repo](#working-in-this-repo)).

Code that reads this shape directly:

- `analysis/initial_analysis.ipynb` sets `RESULTS_DIR = Path("../results") / RUN_GROUP` (relative to the notebook) and reads one run group at a time. If you rename a top-level or `metrics` key, update its `summary` and `examples_df` construction. Its disagreement and `all_failed` analysis only looks at samples where `verification.success == True`.
- `experiments/summarize_results.py` and `experiments/categorize_failures.py`.

Each example also stores `gold_answer`. Results files written before `gold_answer` and `error_type` existed can't be fully diagnosed. Regenerate them instead of comparing them with new runs.

## For AI agents

### Working in this repo

- Config is the source of truth for experiment parameters. The schema is the pydantic models in `runner.py`. Don't hard-code parameters in source. Only the `model` and `strategy` blocks are required; `dataset`, `verifier`, and `output` have defaults.
- Sampler settings are backend-dependent when left unset. Transformers falls back to the model's `generation_config.json` (Qwen2.5: `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`); MLX applies none. Set all three explicitly to compare backends.
- To sweep N for the accuracy-vs-compute curve, change only `strategy.num_samples` (or use `strategy.name: greedy` for N=1). Keep `dataset.max_examples` fixed across the sweep, and give every config in the sweep the same `output.run_group`. See `configs/validation-20q/`.
- Never edit a prompt version that has results; add a new version. Develop prompts on the dev slice (`dataset.start_example: 200`, validation questions 200–399) and keep the first 200 for reported numbers. See `prompts/README.md`.
- When a run group finishes, add an entry to `EXPERIMENTS.md` (question, config, finding, caveats) and refresh its results table with `python experiments/summarize_results.py --write`. Record any sampler or backend difference between groups; it limits what can be compared.
- If you change the pipeline flow, update the diagrams in `docs/pipeline.md`.
- Out of scope for now; add only if an experiment's results motivate it: MCTS, multi-agent frameworks, process reward models (PRMs), experiment tracking (W&B, MLflow), distributed or cloud inference, databases.

### Testing

```bash
pytest tests/ -v                         # full suite, no GPU required
pytest tests/ -v -k "not finqa_task"     # skip the one test that needs network access
```

Only `test_finqa_task.py` downloads real data from the Hub. Every other test runs offline with `ScriptedLLM` (a fake `LLM` in `test_sampling_strategy.py`) or the fake dataclass builders `make_result` and `make_question`.
