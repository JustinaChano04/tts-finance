#!/usr/bin/env python
"""Summarize every experiment in results/ as a markdown table.

    python experiments/summarize_results.py            # print the table
    python experiments/summarize_results.py --write    # refresh the table inside EXPERIMENTS.md
"""

import argparse
import json
import re
from pathlib import Path

LOG_PATH = Path("EXPERIMENTS.md")
START, END = "<!-- results:start -->", "<!-- results:end -->"

# (header, row key, right-aligned)
COLUMNS = [
    ("Group", "group", False),
    ("Model", "model", False),
    ("Prompt", "prompt", False),
    ("Table", "table", False),
    ("Backend", "backend", False),
    ("Sampler (top_p/top_k/rep)", "sampler", False),
    ("N", "n", True),
    ("Qs", "questions", True),
    ("Accuracy", "accuracy", True),
    ("pass@N", "pass_at_n", True),
    ("Single-sample", "sample_acc", True),
    ("Tokens/q", "tokens", True),
]


def pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def short_model(name: str) -> str:
    size = re.search(r"(\d+(?:\.\d+)?B)", name)
    quant = "4-bit" if "4bit" in name else "bf16"
    return f"{size.group(1)} {quant}" if size else name


def load_rows(results_dir: Path) -> list[dict]:
    rows = []
    for path in results_dir.glob("*/*.json"):
        with open(path) as f:
            e = json.load(f)
        m = e.get("metrics", {})
        d = m.get("diagnostics", {})
        model = e.get("model", "?")
        # Runs from before backend/sampler fields were recorded: only the MLX backend
        # used mlx-community weights, and it applied no top_p/top_k/penalty.
        backend = e.get("backend") or (
            "mlx" if model.startswith("mlx-community/") else "transformers"
        )
        if "top_p" in e:
            sampler = "/".join(
                "-" if e[k] is None else str(e[k])
                for k in ("top_p", "top_k", "repetition_penalty")
            )
        else:
            sampler = "none" if backend == "mlx" else "model default"
        rows.append(
            {
                "group": path.parent.name,
                "model": short_model(model),
                "prompt": e.get("prompt_version", "v1"),
                "table": e.get("table_format", "pipe"),
                "backend": backend,
                "sampler": sampler,
                "n": e.get("num_samples"),
                "questions": m.get("num_examples"),
                "accuracy": m.get("accuracy"),
                "pass_at_n": d.get("pass_at_n"),
                "sample_acc": d.get("sample_accuracy"),
                "tokens": m.get("average_tokens"),
                "timestamp": e.get("timestamp", ""),
            }
        )
    # Newest group first (matching EXPERIMENTS.md), then model size and N within a group.
    newest = {}
    for r in rows:
        newest[r["group"]] = max(newest.get(r["group"], ""), r["timestamp"])
    rows.sort(key=lambda r: (r["model"], r["n"] or 0))
    rows.sort(key=lambda r: newest[r["group"]], reverse=True)
    return rows


def render(rows: list[dict]) -> str:
    cells = []
    for r in rows:
        cells.append(
            [
                pct(r[k])
                if k in ("accuracy", "pass_at_n", "sample_acc")
                else "-"
                if r[k] is None
                else f"{r[k]:.0f}"
                if k == "tokens"
                else str(r[k])
                for _, k, _ in COLUMNS
            ]
        )
    headers = [h for h, _, _ in COLUMNS]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]

    def line(values):
        parts = [
            v.rjust(w) if COLUMNS[i][2] else v.ljust(w)
            for i, (v, w) in enumerate(zip(values, widths))
        ]
        return "| " + " | ".join(parts) + " |"

    separator = (
        "|"
        + "|".join(
            ("-" * (w + 1) + ":") if COLUMNS[i][2] else ("-" * (w + 2))
            for i, w in enumerate(widths)
        )
        + "|"
    )
    out, previous = [line(headers), separator], None
    for r, c in zip(rows, cells):
        # Blank group name on repeat rows keeps each run group visually together.
        out.append(line(["" if r["group"] == previous else c[0]] + c[1:]))
        previous = r["group"]
    return "\n".join(out)


def write_log(table: str) -> None:
    text = LOG_PATH.read_text()
    block = f"{START}\n{table}\n{END}"
    if START in text and END in text:
        before, rest = text.split(START, 1)
        text = before + block + rest.split(END, 1)[1]
    else:
        raise SystemExit(f"Add the {START} / {END} markers to {LOG_PATH} first.")
    LOG_PATH.write_text(text)
    print(f"Updated results table in {LOG_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", nargs="?", default="results")
    parser.add_argument("--write", action="store_true", help="refresh the table in EXPERIMENTS.md")
    args = parser.parse_args()
    table = render(load_rows(Path(args.results_dir)))
    write_log(table) if args.write else print(table)


if __name__ == "__main__":
    main()
