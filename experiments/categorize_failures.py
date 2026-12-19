#!/usr/bin/env python
"""Sort every wrongly-answered question in a results file into a failure category.

    python experiments/categorize_failures.py results/<group>/<file>.json [--examples 3] [--csv out.csv]

Categories, checked in this order (a question gets exactly one):

  all_failed       no sample executed successfully
  vote_lost        a correct sample existed but a wrong answer won the vote
  tie_lost         a correct answer tied for most votes and lost the tie-break
  code_failure     no sample correct, and most samples failed to run
  scale_or_sign    no sample correct; the typical wrong answer is a unit-factor, sign or near miss
  wrong_operands   no sample correct; the code does not use the numbers the gold program uses
                   (wrong table cell, year or value read from the text)
  missed_division  all gold numbers are in the code but it never divides, while the gold program does
                   (percentage / ratio / average step left out)
  wrong_operation  all gold numbers are in the code but the result is still wrong
                   (wrong formula or arithmetic)

The last four use the gold program from FinQA as a reference, so they are heuristics: they tell you
which kind of mistake to look at first, not why the model made it. Read the printed examples.

`wrong_operands` is split further by what happened to the gold numbers the code lacks:

  unit_rescaled          the code has the same figure at another scale (503.215 for 503215, 0.32 for 32)
  value_not_in_context   the code uses a figure that appears nowhere in the filing text (rounded, computed
                         or invented), e.g. 2200 where the table says 2228
  incomplete             the code uses only gold figures, but not all of them (a figure or step left out)
  different_cell         every gold figure is in the filing but the code took other figures instead
                         (wrong row, column or year)
  gold_not_in_context    a gold figure is not in the filing text at all (derived value or gold-label noise)
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation.diagnostics import question_tag, sample_tag  # noqa: E402
from tasks.finqa import FinQATask  # noqa: E402
from verifiers.matching import matches_gold, vote_groups  # noqa: E402

NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*")
ORDER = [
    "vote_lost", "tie_lost", "all_failed", "code_failure",
    "scale_or_sign", "wrong_operands", "missed_division", "wrong_operation",
]


def as_obj(d):
    return json.loads(json.dumps(d), object_hook=lambda x: SimpleNamespace(**x))


def numbers_in(text: str) -> list[float]:
    values = []
    for token in NUMBER.findall(text or ""):
        try:
            values.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return values


def gold_operands(program: str) -> list[float]:
    """Numeric operands of a FinQA program, e.g. 'divide(637, const_5)' -> [637]."""
    stripped = re.sub(r"#\d+|const_\w+", "", program or "")
    return numbers_in(stripped)


def has_number(values: list[float], target: float) -> bool:
    """Whether `target` is among `values`, ignoring sign: a gold program can write 38957 where the
    code correctly holds the negative value -38957."""
    return any(abs(abs(v) - abs(target)) <= 1e-6 * max(abs(target), 1.0) for v in values)


SCALES = (100, 1e3, 1e6, 1e9)
TRIVIAL = {0, 1, 2, 3, 4, 5, 10, 12, 100, 1000}


def context_numbers(question) -> list[float]:
    table = "\n".join(" ".join(map(str, row)) for row in question.table)
    return numbers_in(" ".join([question.pre_text, table, question.post_text, question.question]))


def operand_subtype(code: str, program: str, question) -> str:
    """Why a `wrong_operands` question used different figures than the gold program."""
    code_numbers = numbers_in(code)
    missing = [x for x in gold_operands(program) if not has_number(code_numbers, x)]
    if missing and all(
        any(has_number(code_numbers, x * f) or has_number(code_numbers, x / f) for f in SCALES) for x in missing
    ):
        return "unit_rescaled"
    context = context_numbers(question)
    gold = gold_operands(program)
    others = [
        v for v in code_numbers
        if v not in TRIVIAL and not (1990 <= v <= 2030) and not has_number(gold, v)
    ]
    if any(not has_number(context, v) for v in others):
        return "value_not_in_context"
    if not others:
        # Only gold figures appear, just not all of them: a figure or step was left out.
        return "incomplete"
    if all(has_number(context, x) for x in missing):
        return "different_cell"
    return "gold_not_in_context"


def representative(result, tolerance, mode):
    """The executed sample that best stands for the wrong answer: first in the winning group."""
    executed = [t for t in result.trajectories if t.verification and t.verification.success and t.verification.answer is not None]
    if not executed:
        return result.trajectories[0] if result.trajectories else None
    groups = vote_groups([t.verification.answer for t in executed], tolerance, mode)
    winner = min(groups, key=lambda g: (-g.size, g.first_index))
    for t in executed:
        if abs(t.verification.answer - winner.value) <= 1e-9 * max(abs(winner.value), 1.0):
            return t
    return executed[0]


def categorize(result, program: str, tolerance: float, mode: str) -> str:
    q_tag = question_tag(result, tolerance, mode)
    if q_tag in ("vote_lost", "tie_lost", "all_failed"):
        return q_tag

    tags = [sample_tag(s, result.gold_answer, tolerance) for s in result.trajectories]
    failed = sum(1 for t in tags if t not in ("correct", "percent_scale", "wrong_value", "unit_scale", "sign_flip", "near_miss"))
    if failed * 2 > len(tags):
        return "code_failure"

    rep = representative(result, tolerance, mode)
    rep_tag = sample_tag(rep, result.gold_answer, tolerance) if rep else "wrong_value"
    if rep_tag in ("unit_scale", "sign_flip", "near_miss"):
        return "scale_or_sign"

    code_numbers = numbers_in(rep.code if rep else "")
    operands = gold_operands(program)
    if operands and not all(has_number(code_numbers, x) for x in operands):
        return "wrong_operands"
    if "divide" in (program or "") and rep and "/" not in (rep.code or ""):
        return "missed_division"
    return "wrong_operation"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_file")
    parser.add_argument("--examples", type=int, default=2, help="examples to print per category")
    parser.add_argument("--csv", help="write one row per wrong question to this file")
    args = parser.parse_args()

    experiment = json.load(open(args.results_file))
    tolerance = experiment["verifier"]["tolerance"]
    mode = experiment["verifier"]["match_mode"]

    questions = {q.id: q for q in FinQATask(split="validation").load()}
    rows, counts, subtype_counts = [], Counter(), Counter()
    for ex in experiment["examples"]:
        if ex["correct"] or ex["gold_answer"] is None:
            continue
        question = questions[ex["question_id"]]
        result = as_obj(ex)
        category = categorize(result, question.gold_program, tolerance, mode)
        counts[category] += 1
        rep = representative(result, tolerance, mode)
        subtype = operand_subtype(rep.code or "", question.gold_program, question) if category == "wrong_operands" and rep else ""
        subtype_counts[subtype] += 1 if subtype else 0
        rows.append({
            "question_id": ex["question_id"], "category": category, "subtype": subtype, "question": question.question,
            "gold": ex["gold_answer"], "voted": ex["final_answer"], "gold_program": question.gold_program,
            "code": (rep.code if rep else "") or "",
        })

    n = len(experiment["examples"])
    wrong = sum(counts.values())
    print(f"{Path(args.results_file).name}: {wrong} wrong of {n} ({wrong / n:.1%})\n")
    print(f"{'category':<17}{'count':>6}{'of wrong':>10}{'of all':>9}")
    for cat in ORDER:
        if counts[cat]:
            print(f"{cat:<17}{counts[cat]:>6}{counts[cat] / wrong:>10.0%}{counts[cat] / n:>9.1%}")

    if subtype_counts.get(next(iter(subtype_counts), ""), 0) or any(subtype_counts.values()):
        print("\nwrong_operands, by what happened to the gold figures:")
        for sub, n_sub in subtype_counts.most_common():
            if sub:
                print(f"  {sub:<22}{n_sub:>4}")

    for cat in ORDER:
        shown = [r for r in rows if r["category"] == cat][: args.examples]
        for r in shown:
            label = f"{cat}/{r['subtype']}" if r["subtype"] else cat
            print(f"\n--- {label}: {r['question_id']}\nQ: {r['question']}\ngold {r['gold']} (program: {r['gold_program']})  voted {r['voted']}")
            print("representative code:\n" + "\n".join("    " + line for line in r["code"].strip().splitlines()[:14]))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
