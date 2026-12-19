# Experiment log

This log records what each run group in `results/` tested, how it was configured, and what it found. Entries are newest first.

## Defaults

Unless an entry says otherwise, every run uses:

- FinQA `validation` split
- Prompt `v1` (`prompts/finqa/v1.txt`) and the `pipe` table format
- Temperature 0.7 and `max_new_tokens` 512
- `percent_scale` matching with tolerance 0.01

The 200-question groups use the first 200 validation questions (the test set). The 20-question groups use the first 20 of the same list, so questions `#0`–`#19` mean the same thing everywhere. `prompt-dev-200-400` uses questions 200–399 (the prompt-development set).

## Adding an entry

When a run group finishes:

1. Refresh the results table:

   ```bash
   python experiments/summarize_results.py --write
   ```

   Without `--write`, the script only prints the table.

2. Add a section below the table with the question, the config, the result, and any caveat that limits how far the numbers can be trusted.
3. Mark any entry that the new run replaces as **superseded**.

---

## Results table

Every run in `results/`, newest group first. This table is generated; don't edit it by hand.

- **Accuracy** is voted accuracy under `percent_scale` matching.
- **Single-sample** is the accuracy of individual samples before voting.
- **Sampler** `none` means temperature only. `model default` means the model's own `generation_config.json`, which for Qwen2.5 is `0.8/20/1.05`.

<!-- results:start -->
| Group                   | Model    | Prompt | Table    | Backend      | Sampler (top_p/top_k/rep) |  N |  Qs | Accuracy | pass@N | Single-sample | Tokens/q |
|-------------------------|----------|--------|----------|--------------|---------------------------|---:|----:|---------:|-------:|--------------:|---------:|
| prompt-dev-200-400      | 7B 4-bit | v2     | pipe     | mlx          | 0.8/20/1.05               |  4 | 200 |    68.0% |  76.0% |         64.6% |     6997 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  4 | 200 |    70.5% |  78.0% |         68.1% |     5659 |
|                         | 7B 4-bit | v1     | original | mlx          | 0.8/20/1.05               |  4 | 200 |    71.0% |  76.0% |         67.5% |     5593 |
| validation-200q-matched | 3B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  1 | 200 |    42.5% |  42.5% |         42.5% |     1496 |
|                         | 3B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  4 | 200 |    55.5% |  65.5% |         43.5% |     6003 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  1 | 200 |    67.5% |  67.5% |         67.5% |     1441 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  4 | 200 |    74.0% |  78.5% |         69.5% |     5766 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               |  8 | 200 |    73.5% |  81.5% |         67.5% |    11536 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | 0.8/20/1.05               | 16 | 200 |    74.0% |  82.5% |         68.4% |    23087 |
| validation-200q-7b      | 7B 4-bit | v1     | pipe     | mlx          | none                      |  1 | 200 |    65.5% |  65.5% |         65.5% |     1430 |
|                         | 7B 4-bit | v1     | pipe     | mlx          | none                      |  4 | 200 |    70.5% |  77.0% |         66.2% |     5706 |
| validation-200q         | 3B bf16  | v1     | pipe     | transformers | model default             |  4 | 200 |    61.5% |  71.0% |         56.6% |     5847 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             |  8 | 200 |    61.5% |  73.5% |         54.2% |    11672 |
| validation-20q-v2       | 3B bf16  | v1     | pipe     | transformers | model default             |  1 |  20 |    45.0% |  45.0% |         45.0% |     1401 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             |  4 |  20 |    60.0% |  85.0% |         56.2% |     5535 |
| validation-20q          | 3B bf16  | v1     | pipe     | transformers | model default             |  1 |  20 |    50.0% |  50.0% |         50.0% |     1369 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             |  4 |  20 |    70.0% |  70.0% |         52.5% |     5441 |
| v0-legacy               | 3B bf16  | v1     | pipe     | transformers | model default             |  1 |  20 |    20.0% |      - |             - |     1245 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             |  4 |  20 |    25.0% |      - |             - |     5066 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             |  8 |  20 |    35.0% |      - |             - |    10037 |
|                         | 3B bf16  | v1     | pipe     | transformers | model default             | 16 |  20 |    40.0% |      - |             - |    20117 |
<!-- results:end -->

---

## prompt-dev-200-400: original table

**Question.** Does rendering FinQA's original table (`table_ori`) instead of its normalized `table` fix table-reading failures?

**Config.** Identical to the v1 baseline below (prompt v1, `max_new_tokens` 512) except `dataset.table_format: original`. Config `configs/prompt-dev-200-400/v1_original_7b_n4.yaml`, log `results/prompt-dev-200-400/v1_original_7b_n4.log`.

**Why.** The audit of v1 failures found 7 fixable table-reading errors, several caused by the normalized table: data merged into the header row (AES/2002), a lost year header (HII/2014, both column groups labelled 2014), truncated column names (NKE/2016), and empty cells shown as the number `2014`. `table_ori` keeps the filing's headers and dashes; the renderer repeats spanning year headers over their columns, strips HTML and writes `(5)` as `-5`.

**Expectation before the run.** Plausibly 4–5 questions fixed, so the voted-accuracy change will be within noise; compare per question against v1, especially the 7 audited `formatting` cases.

**Result.** No change. 71.0% voted vs. 70.5% for the normalized table, pass@N 76.0% vs. 78.0%, single-sample 67.5% vs. 68.1%, all within noise. Per question it fixed 8 and broke 7, and 5 of the 8 fixes were v1 vote losses (churn).

**The targeted failures did not move.** All 7 audited table-reading failures are still wrong. With a correct header the model still misreads the grid: AES/2002 now sees `2002 | High | Low` with `Second Quarter | 9.17 | 3.55`, yet takes Q1 high 17.84 and Q2 high 9.17; CAT/2017 still uses the guarantees row instead of the total. The three questions the audit marked fixable that did flip (MS/2014-2, HUM/2017-2, ETR/2013-4) were text-vs-table or unit cases, not table layout, and may be churn too.

**Takeaway.** Table layout is not what limits the 7B here; it reads a clean table no better than the normalized one. Keep `pipe` as the default (the original table is still the more faithful input, but it shows no measurable gain).

---

## prompt-dev-200-400: v2 prompt

**Question.** Does a prompt that makes the model ground each figure before computing (prompt `v2`) fix the `wrong_operands` failures found in the v1 review below?

**Config.** Same as the v1 baseline below (7B 4-bit MLX, matched sampler, N=4, questions 200–399) except `dataset.prompt_version: v2` and `max_new_tokens` 1024 instead of 512, because v2 asks for longer reasoning. The token change only affects outputs that would have hit 512 (3 of v1's 800 samples were truncated). Config `configs/prompt-dev-200-400/v2_7b_n4.yaml`, log `results/prompt-dev-200-400/v2_7b_n4.log`.

**What v2 changes** (see `prompts/README.md`): `REASONING:` must state what the question asks for, list each value with its source, and give a plan checked against the requested quantity and unit; values are searched in both table and text and copied exactly, with conversions only in code; the answer uses the unit the question names; definitions for "change", "percentage change" and "percentage of". The changes are bundled.

**Expectation before the run.** The manual read below put the fixable ceiling at about 5–10 questions (+2–5 points), close to the ±3 point noise on 200 questions. Compare per question (fixed vs. broken against v1), and check pass@N and the `truncated` count, not only voted accuracy.

**Result.** No gain. 68.0% voted vs. 70.5% for v1, pass@N 76.0% vs. 78.0%, single-sample 64.6% vs. 68.1%; all within noise, but none in v2's favour. Per question, v2 fixed 12 and broke 17.

**The targeted failure did not move.** None of v1's 16 `different_cell` questions was fixed, and v2 has 18. Most of the swaps are vote churn, not reasoning changes: 7 of the 12 fixes were v1 vote/tie losses and 8 of the 17 breaks are v2 vote/tie losses, which is what close N=4 votes do between runs. The only fixes that look rule-driven are a sign flip (IP/2012, "change from A to B") and one rounded figure (MS/2014-2).

**Side effects.** Code errors rose from 4 to 21 samples (`syntax_error` 2 → 13, `runtime_error` 2 → 8): with values named after table labels, the model writes names with spaces (`pro forma_net_income`) or leading digits (`2018_value`), and once `float('27.5%')`. Only one question was lost to them (L/2015-3, all four samples failed). Truncation went from 3 to 0. Output length rose (median 196 → 247 tokens, +24% tokens per question).

**Takeaway.** Asking the model to state where each figure comes from does not make it pick the right one. Next candidate is to change how the table is presented (e.g. one line per cell with its row and column label) in the harness, tested against v1 with no other prompt change. Keep v1 as the default prompt.

---

## prompt-dev-200-400: v1 baseline

**Question.** What kinds of mistakes does the current prompt produce, on questions not used for reporting?

**Config.** 7B 4-bit MLX, matched sampler, N=4, on validation questions 200–399 (`dataset.start_example: 200`). This slice is the prompt-development set; the first 200 stay untouched as the test set. Config in `configs/prompt-dev-200-400/`.

**Result.** 70.5% voted (141/200), pass@N 78.0%, against 74.0% on the first 200 with the same setup (within the ±3 point noise, slice is slightly harder).

**Failure categories** (`experiments/categorize_failures.py`, 57 wrong; the first-200 run in brackets): `wrong_operands` 23 [23 of 51], `vote_lost` + `tie_lost` 15 [9], `wrong_operation` 11 [8], `scale_or_sign` 4 [8], `missed_division` 2 [3], code failures 2 [0]. About 40–45% of failures in both sets use different figures than the gold program.

**Inside wrong operands.** Most are other figures from the same filing (`different_cell`: 16 of 23 here, 17 of 23 on the first 200), a few leave a figure or step out (`incomplete`: 4 and 3), and very few use a figure that is not in the filing (2 and 1) or a unit rescale (1 and 2). So the main problem is locating the right figure, not inventing one.

**Manual read of the 16 `different_cell` dev cases** (one reviewer, subjective; figures and their table positions in `results/prompt-dev-200-400/different_cell_figures.txt`): 5 are clear table-lookup errors (wrong row or column, mostly in wide tables with multi-level headers: e.g. HII took the funded/unfunded columns instead of `total backlog`, IP/2005 took `total` where the question says `total debt`); 5 take a different number from the filing text than the gold program does or use the table where the gold uses the text; 5 are ambiguous readings where the model's choice is defensible; 1 has an odd gold program. So at most about 5–10 of the 200 questions look fixable by better figure-grounding, a gain of roughly 2–5 points.

**Audit of the 42 questions with no correct sample** (one reviewer, `results/prompt-dev-200-400/audit_none_correct_v1.csv`): 13 have a wrong gold label (in most of them the model's answer is right, e.g. market cap computed as shares ÷ price), 11 are ambiguous readings, and 18 look fixable: 7 table reading (merged or truncated headers, total vs. part), 4 text vs. table, 3 reasoning, 2 sign, 2 units. So about 24 of the 59 wrong dev questions cannot be fixed by any change to the model or pipeline, and the reachable ceiling is about 141 + 15 vote losses + 18 = 174 (87%).

The categories are heuristics based on the FinQA gold program; read the examples in `results/prompt-dev-200-400/failures_baseline.csv` before trusting a label.

---

## validation-200q-matched

**Question.** Does 7B beat 3B once backend, quantization and sampler are identical, and where do extra samples stop helping?

**Config.** Both models via MLX 4-bit (`mlx-community/Qwen2.5-{3B,7B}-Instruct-4bit`), `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05` (Qwen's own defaults). 7B at N=1, 4, 8, 16; 3B at N=1, 4. Configs in `configs/validation-200q-matched/`.

**Result.** 7B: 67.5%, 74.0%, 73.5%, 74.0% at N=1, 4, 8, 16. 3B: 42.5% and 55.5% at N=1 and 4. At N=4 the 7B is +18.5 points over the 3B (44 questions fixed, 7 broken), and 7B at N=1 beats 3B at N=4 at about a quarter of the tokens.

**Where voting stops.** For the 7B, N=4 is as good as N=16 (differences are within the ±3 point noise). `pass@N` still rises (78.5%, 81.5%, 82.5%) but the number of questions with a correct sample that lost the vote grows from 9 to 17, so the gain is unreachable by voting. A better selector has at most about 8 points to recover at N=16.

**Matching the sampler.** The 7B gained about 2 points at N=1 and 3.5 at N=4 over `validation-200q-7b`.

**Caveat.** The 3B 4-bit run is much weaker than the earlier 3B bf16 runs: 13% of its N=1 samples fail to produce a usable answer (vs 2% for the 7B), and single-sample accuracy is 43.5% vs 56.6% for bf16. Quantization or the MLX backend appears to hurt the 3B, so the 3B-vs-7B gap is probably overstated. A 3B bf16 run on MLX would separate the two. One run per setting; 200 questions is about ±3 points.

**Notebook.** `analysis/analysis_matched.ipynb`.

---

## validation-200q-7b

**Question.** Does a larger model help, and does voting help it?

**Config.** `mlx-community/Qwen2.5-7B-Instruct-4bit` on the MLX backend, N=1 and N=4. Temperature only: no `top_p`, `top_k` or repetition penalty.

**Result.** 65.5% at N=1 and 70.5% at N=4 (pass@N 77.0%). At N=4 the 7B uses the same tokens per question as the 3B at N=4 (about 5.7k) for +9 points. Paired against 3B N=4: 30 questions fixed, 12 broken.

**Caveat: not directly comparable with `validation-200q`.**

- The 3B runs got `top_p=0.8`, `top_k=20` and `repetition_penalty=1.05` implicitly from the model's `generation_config.json`; the MLX runs had none of them.
- The 7B is also 4-bit and runs on a different backend.

The sampler difference changes sample diversity, so the N=1 to N=4 gain is the least reliable number. `validation-200q-matched` reruns this with the sampler matched.

**Notebook.** `analysis/analysis_7b_vs_3b.ipynb`.

---

## validation-200q

**Question.** Does going from N=4 to N=8 help a 3B model at realistic sample size?

**Config.** `Qwen/Qwen2.5-3B-Instruct`, bf16, `transformers` on MPS, N=4 and N=8. Sampler settings are the model's `generation_config.json` defaults (`top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`). Run with all verifier and voting fixes below (including scale-aware voting).

**Result.** 61.5% at both N (123/200); pass@N 71.0% to 73.5%. Doubling tokens bought nothing: 9 questions flipped up and 9 down. At N=8, 24 questions had a correct sample that lost the vote.

**Why votes lose.** Of those 24, 20 had a wrong answer with strictly more votes than the correct one. For 22 of 24 the winning answer is unrelated to gold: the model misread the question (absolute change instead of percentage, count instead of sum) rather than slipping on a unit or scale. A numeric or rule-based selector would recover few of them.

**Caveat.** No N=1 run. 200 questions is about ±3 points of noise per figure.

**Notebook.** `analysis/analysis_validation_200q.ipynb`.

---

## validation-20q-v2

Same configs as `validation-20q`, rerun after the bare-expression fix. N=1 and N=4, 3B. With 20 questions, each question is worth 5 points, so read the results as counts, not rates.

**Changes since `validation-20q`** (commit `29662cd`, Oct 1):

- Code that ends in a bare expression without assigning `answer` is now run with that expression recovered as the answer, and flagged `recovered_from_expression`. Before this, such samples counted as `no_answer_var` failures.
- The prompt now says variable names cannot start with a digit (use `shares_2013`, not `2013_shares`), which removes a source of syntax errors.

**Still on the old voting.** Scale-aware voting, earliest-sample tie-breaks and the relative tolerance floor (commit `bb2e936`) landed about four hours *after* these runs, so v2 votes with the earlier rules. `validation-200q` and later runs use the new ones.

**Notebook.** `analysis/analysis_fixed_verifier.ipynb`.

---

## validation-20q

First 20-question sweep after error attribution and the `percent_scale` scoring fix (commit `d790159`, Sep 29). N=1 and N=4, 3B, run Sep 30. Superseded by `validation-20q-v2`, which has the bare-expression fix and the digit-leading-name prompt rule.

---

## v0-legacy

N=1, 4, 8, 16 on 20 questions, from before error attribution and before `gold_answer` was stored. Cannot be fully diagnosed. Kept only for the early accuracy-vs-N shape; do not compare with newer runs.

---

## Open questions

- How much of the 3B-vs-7B gap comes from 4-bit quantization or the MLX backend? A 3B bf16 run on MLX would separate the two. (`validation-200q-matched`)
- Does presenting the table one cell per line, with its row and column label, fix `different_cell` failures? Test against prompt v1 with no other change. (`prompt-dev-200-400: v2 prompt`)
- Greedy vs. sampling at N=1, and a small temperature sweep, on the 7B.
- Does a stronger selector (LLM judge) recover the 8 `vote_lost` questions (3B, N=8) that had 3 correct samples? For the 7B at N=16, a better selector has at most about 8 points to recover.
- Resample the 7B N=16 run to estimate accuracy at every N from 1 to 16 with confidence intervals. Its k=1 estimate should land near the 7B N=1 run (67.5%).
- A 3B bf16 N=1 run in the `validation-200q` setup, so its N-scaling curve shares an x-axis with the others.
