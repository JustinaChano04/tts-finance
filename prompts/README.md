# Prompt versions

This folder holds the prompt templates, one file per version, and a changelog of what each version changes.

## About the templates

Each template lives at `prompts/<task>/<version>.txt`. A run picks one with `dataset.prompt_version` in its config (default `v1`), and the version is saved in each results file.

Templates are filled with Python's `str.format` using these placeholders:

- `{pre_text}`: filing text before the table
- `{table}`: the rendered table
- `{post_text}`: filing text after the table
- `{question}`: the question

To write a literal brace, use `{{` or `}}`.

> [!IMPORTANT]
> `src/strategies/base.py::parse_model_response` parses the output format: `REASONING:`, a fenced code block after `CODE:`, and `ANSWER:`. A new version may add structure inside these sections, but must keep all three markers.

## Adding a version

1. Copy the latest template to a new file, for example `prompts/finqa/v3.txt`. Never edit a version that already has results.
2. Develop and compare it on the dev slice: validation questions 200–399 (`dataset.start_example: 200`).
3. Once the version is frozen, run it once on the first 200 questions for the reported number.
4. Add it to the changelog below.

## Changelog

### v1

The original prompt, unchanged: the three output sections and five rules for the code.

### v2

Adds guidance for choosing figures, based on a failure review on the dev slice (see the `prompt-dev-200-400` entries in [the experiment log](../EXPERIMENTS.md)):

- A structured start to `REASONING:`: what the question asks for, then each needed value with its source, then a plan checked against the requested quantity and unit.
- Rules for choosing values: search both table and text and justify the choice, match row and column, copy figures exactly, and convert only in code.
- Definitions of "change", "percentage change", and "percentage of".
- A rule to name each value in the code with a source comment.
- A rule to answer in the unit the question names.

v2 has no examples and no question-specific content. The changes are bundled, so an ablation is needed to say which part helps.

Run v2 with `max_new_tokens: 1024` (v1 uses 512), because the structured reasoning is longer.
