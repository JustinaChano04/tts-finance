"""Loads a YAML experiment config and runs it end to end.

load config -> load model -> load task -> load strategy -> run every
example -> verify -> compute metrics -> save one JSON file per experiment.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import uuid
from pathlib import Path

import yaml
from pydantic import BaseModel
from tqdm import tqdm

from evaluation.evaluator import Evaluator
from models.local_llm import LLM, LocalLLM
from strategies.base import InferenceResult, InferenceStrategy
from strategies.greedy import GreedyStrategy
from strategies.sampling import SamplingStrategy
from tasks.base import Task
from tasks.finqa import FinQATask
from verifiers.matching import MatchMode
from verifiers.python_executor import PythonExecutorVerifier


class ModelConfig(BaseModel):
    name: str
    # "transformers" (torch, device/dtype apply) or "mlx" (Apple Silicon, mlx-lm).
    backend: str = "transformers"
    device: str = "auto"
    dtype: str = "auto"
    temperature: float = 0.7
    max_new_tokens: int = 512
    # Sampler controls. None = the backend's default: transformers falls back to the
    # model's generation_config.json (Qwen ships top_p=0.8, top_k=20, repetition_penalty=1.05),
    # mlx applies no truncation or penalty. Set all three explicitly to compare backends.
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None


class DatasetConfig(BaseModel):
    name: str = "finqa"
    split: str = "validation"
    # Skip the first `start_example` questions, then take `max_examples`. Lets a run use
    # a slice disjoint from the questions used for reporting (e.g. a prompt-dev set).
    start_example: int = 0
    # Prompt template under prompts/<dataset>/<version>.txt.
    prompt_version: str = "v1"
    # Table rendered into the prompt: "pipe" (FinQA's normalized `table`) or
    # "original" (`table_ori`, as extracted from the filing). See tasks/finqa.py.
    table_format: str = "pipe"
    max_examples: int | None = None


class StrategyConfig(BaseModel):
    name: str
    num_samples: int = 1


class VerifierConfig(BaseModel):
    timeout_seconds: float = 5.0
    tolerance: float = 0.01
    # "percent_scale" also accepts answer == gold*100 or gold/100, because
    # FinQA's gold labels mix percent and decimal scales. See verifiers/matching.py.
    match_mode: MatchMode = "percent_scale"


class OutputConfig(BaseModel):
    results_dir: str = "results/"
    # Subfolder of results_dir for this run, e.g. "validation-20q". Runs meant
    # to be compared (one N sweep) should share a group.
    run_group: str | None = None


class ExperimentConfig(BaseModel):
    model: ModelConfig
    dataset: DatasetConfig = DatasetConfig()
    strategy: StrategyConfig
    verifier: VerifierConfig = VerifierConfig()
    output: OutputConfig = OutputConfig()


def load_config(config_path: str) -> ExperimentConfig:
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(**raw)


def build_model(cfg: ModelConfig) -> LLM:
    if cfg.backend == "mlx":
        from models.mlx_llm import MLXLLM

        print(f"Loading model {cfg.name} (backend=mlx)...")
        return MLXLLM(
            cfg.name,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repetition_penalty=cfg.repetition_penalty,
        )
    if cfg.backend == "transformers":
        print(f"Loading model {cfg.name} (device={cfg.device}, dtype={cfg.dtype})...")
        return LocalLLM(
            cfg.name,
            device=cfg.device,
            dtype=cfg.dtype,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repetition_penalty=cfg.repetition_penalty,
        )
    raise ValueError(f"unknown model backend: {cfg.backend}")


def build_task(cfg: DatasetConfig) -> Task:
    if cfg.name == "finqa":
        return FinQATask(
            split=cfg.split,
            max_examples=cfg.max_examples,
            start_example=cfg.start_example,
            prompt_version=cfg.prompt_version,
            table_format=cfg.table_format,
        )
    raise ValueError(f"unknown dataset: {cfg.name}")


def build_strategy(
    strategy_cfg: StrategyConfig, model_cfg: ModelConfig, verifier_cfg: VerifierConfig
) -> InferenceStrategy:
    if strategy_cfg.name == "greedy":
        return GreedyStrategy(max_new_tokens=model_cfg.max_new_tokens)
    if strategy_cfg.name == "sampling":
        return SamplingStrategy(
            num_samples=strategy_cfg.num_samples,
            temperature=model_cfg.temperature,
            max_new_tokens=model_cfg.max_new_tokens,
            tolerance=verifier_cfg.tolerance,
        )
    raise ValueError(f"unknown strategy: {strategy_cfg.name}")


def _result_to_dict(result: InferenceResult) -> dict:
    return dataclasses.asdict(result)


def run_experiment(config_path: str) -> Path:
    cfg = load_config(config_path)

    model = build_model(cfg.model)

    task = build_task(cfg.dataset)
    print(
        f"Loading dataset {cfg.dataset.name}:{cfg.dataset.split} (max_examples={cfg.dataset.max_examples})..."
    )
    questions = task.load()
    print(f"Loaded {len(questions)} questions.")

    verifier = PythonExecutorVerifier(
        timeout_seconds=cfg.verifier.timeout_seconds,
        tolerance=cfg.verifier.tolerance,
        match_mode=cfg.verifier.match_mode,
    )
    strategy = build_strategy(cfg.strategy, cfg.model, cfg.verifier)

    results: list[InferenceResult] = []
    progress = tqdm(questions, unit="q", dynamic_ncols=True)
    num_correct = 0
    for i, question in enumerate(progress, start=1):
        result = strategy.run(question, model, verifier, task.build_prompt)
        results.append(result)
        num_correct += bool(result.correct)
        status = "correct" if result.correct else "incorrect"
        # tqdm.write keeps the bar intact and, unlike print, flushes immediately.
        tqdm.write(
            f"[{i}/{len(questions)}] {question.id}: {status} (final_answer={result.final_answer})"
        )
        progress.set_postfix(acc=f"{num_correct / i:.1%}")

    metrics = Evaluator(
        tolerance=cfg.verifier.tolerance, match_mode=cfg.verifier.match_mode
    ).evaluate(results)
    print(f"Metrics: {json.dumps(metrics, indent=2)}")

    timestamp = datetime.datetime.now(datetime.timezone.utc)
    experiment_id = (
        f"{cfg.strategy.name}_n{cfg.strategy.num_samples}_"
        f"{timestamp.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )

    output = {
        "experiment_id": experiment_id,
        "run_group": cfg.output.run_group,
        "timestamp": timestamp.isoformat(),
        "model": cfg.model.name,
        "dataset": f"{cfg.dataset.name}:{cfg.dataset.split}",
        "strategy": cfg.strategy.name,
        "num_samples": cfg.strategy.num_samples,
        "temperature": cfg.model.temperature,
        "max_new_tokens": cfg.model.max_new_tokens,
        "prompt_version": cfg.dataset.prompt_version,
        "table_format": cfg.dataset.table_format,
        "backend": cfg.model.backend,
        "top_p": cfg.model.top_p,
        "top_k": cfg.model.top_k,
        "repetition_penalty": cfg.model.repetition_penalty,
        "verifier": cfg.verifier.model_dump(),
        "metrics": metrics,
        "examples": [_result_to_dict(r) for r in results],
    }

    results_dir = Path(cfg.output.results_dir)
    if cfg.output.run_group:
        results_dir = results_dir / cfg.output.run_group
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{experiment_id}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved results to {out_path}")

    return out_path
