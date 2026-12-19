"""FinQA dataset loading and prompt construction.

Loads `wujian123/finqa`, a Parquet mirror of the original FinQA release
(pre_text / post_text / table / qa.program / qa.exe_ans). The original
`dreamerdeo/finqa` and `ibm-research/finqa` repos rely on a Hugging Face
"dataset script" loader that current `datasets` versions no longer execute,
so this mirror is used instead — the row schema matches the FinQA paper.

Each row carries two versions of the table. `table` is FinQA's normalized
grid (lowercased, commas removed, multi-row headers merged into one, and "—"
garbled to "2014"); `table_ori` is the table as extracted from the filing.
`table_format` picks which one goes into the prompt ("pipe" = `table`, the
original default; "original" = `table_ori`).
"""

from __future__ import annotations

import re
from pathlib import Path

from datasets import load_dataset

from tasks.base import FinancialQuestion, Task

HF_DATASET_PATH = "wujian123/finqa"

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts" / "finqa"


def load_prompt_template(version: str) -> str:
    path = PROMPTS_DIR / f"{version}.txt"
    if not path.exists():
        available = sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
        raise ValueError(f"unknown prompt version {version!r}; available: {available}")
    return path.read_text()


TABLE_FORMATS = ("pipe", "original")

_HTML_TAG = re.compile(r"<[^>]+>")
# Accounting negatives as printed in the filing: "(5)", "$(1,234)", "(12.5)%".
_PAREN_NEGATIVE = re.compile(r"^(\$?)\s*\(([\d,.]+)\)\s*(%?)$")


def _format_table(table: list[list[str]]) -> str:
    return "\n".join(" | ".join(str(cell) for cell in row) for row in table)


def _clean_original_cell(cell: str) -> str:
    cell = " ".join(_HTML_TAG.sub(" ", str(cell)).split())
    match = _PAREN_NEGATIVE.match(cell)
    if match:
        dollar, number, percent = match.groups()
        cell = f"{dollar}-{number}{percent}"
    return cell


def _format_original_table(table: list[list[str]]) -> str:
    """Render `table_ori` (the table as extracted from the filing) as pipe rows.

    `table_ori` keeps multi-row headers as separate, shorter rows (e.g. a year
    spanning Funded / Unfunded / Total columns). A short row above the first
    full-width row is a spanning header: each of its labels is repeated across
    the columns it covers so every column lines up with its year. A header
    with a single label (spanning every column) and other short rows are
    padded with empty cells. HTML tags are dropped and "(5)" becomes
    "-5"; commas, "$" and "—" stay as printed.
    """
    rows = [[_clean_original_cell(c) for c in row] for row in table]
    width = max((len(r) for r in rows), default=0)
    in_header = True
    rendered = []
    for row in rows:
        if len(row) == width:
            in_header = False
        elif in_header and len(row) > 2 and (width - 1) % (len(row) - 1) == 0:
            span = (width - 1) // (len(row) - 1)
            row = row[:1] + [label for label in row[1:] for _ in range(span)]
        else:
            row = row + [""] * (width - len(row))
        rendered.append(row)
    return _format_table(rendered)


def _parse_gold_answer(qa: dict) -> float | None:
    exe_ans = qa.get("exe_ans")
    if isinstance(exe_ans, (int, float)):
        return float(exe_ans)

    raw = str(qa.get("answer", "")).strip()
    raw = raw.replace(",", "").replace("$", "")
    is_percent = raw.endswith("%")
    raw = raw.rstrip("%")
    match = re.search(r"-?\d+\.?\d*", raw)
    if not match:
        return None
    value = float(match.group())
    return value / 100.0 if is_percent else value


class FinQATask(Task):
    def __init__(
        self,
        split: str = "validation",
        max_examples: int | None = None,
        start_example: int = 0,
        prompt_version: str = "v1",
        table_format: str = "pipe",
    ):
        if table_format not in TABLE_FORMATS:
            raise ValueError(f"unknown table format {table_format!r}; available: {list(TABLE_FORMATS)}")
        self.table_format = table_format
        self.prompt_version = prompt_version
        self.prompt_template = load_prompt_template(prompt_version)
        self.split = split
        self.max_examples = max_examples
        self.start_example = start_example

    def load(self) -> list[FinancialQuestion]:
        dataset = load_dataset(HF_DATASET_PATH, split=self.split)
        stop = len(dataset)
        if self.max_examples is not None:
            stop = min(self.start_example + self.max_examples, stop)
        dataset = dataset.select(range(min(self.start_example, stop), stop))

        questions = []
        for example in dataset:
            qa = example["qa"]
            questions.append(
                FinancialQuestion(
                    id=example["id"],
                    question=qa["question"],
                    pre_text="\n".join(example["pre_text"]),
                    post_text="\n".join(example["post_text"]),
                    table=example["table_ori" if self.table_format == "original" else "table"],
                    gold_answer=_parse_gold_answer(qa),
                    gold_program=qa.get("program", ""),
                )
            )
        return questions

    def build_prompt(self, question: FinancialQuestion) -> str:
        return self.prompt_template.format(
            pre_text=question.pre_text,
            table=(_format_original_table if self.table_format == "original" else _format_table)(question.table),
            post_text=question.post_text,
            question=question.question,
        )
