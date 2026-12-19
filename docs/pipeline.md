# Pipeline overview

These diagrams show how one experiment runs, from config file to results file. They mirror the code in `src/`, so update them whenever you change the flow.

1. [End to end](#1-end-to-end): config to results file
2. [One sample](#2-one-sample-generate--parse--verify): generate, parse, verify
3. [Strategies](#3-strategies): greedy vs. N-sample voting
4. [Majority vote](#4-majority-vote): how N answers become one
5. [Swappable parts](#5-swappable-parts): the four extension points

## 1. End to end

`runner.py::run_experiment` wires everything together. The strategy runs once per question; the evaluator only sees the finished `InferenceResult` objects.

```mermaid
flowchart LR
    CFG["configs/*.yaml"] --> RUN["runner.py<br/>run_experiment"]
    RUN --> TASK["Task (FinQATask)<br/>load() questions"]
    TASK -->|"FinancialQuestion"| LOOP{"for each<br/>question"}
    LOOP --> PROMPT["Task.build_prompt<br/>REASONING / CODE /<br/>ANSWER template"]
    PROMPT --> STRAT["InferenceStrategy<br/>greedy or sampling"]
    STRAT -->|"InferenceResult"| COLLECT["collect<br/>results"]
    COLLECT -->|"next question"| LOOP
    COLLECT --> EVAL["Evaluator<br/>accuracy, tokens, latency,<br/>model calls, diagnostics"]
    EVAL --> OUT[("results/&lt;run_group&gt;/<br/>&lt;experiment_id&gt;.json")]
    OUT --> NB["analysis/*.ipynb<br/>summarize_results.py"]

    RUN -.->|"builds from config"| STRAT
    STRAT -->|"generate"| MODEL["LLM backend<br/>Transformers or MLX"]
    STRAT -->|"verify code"| VER["Verifier<br/>PythonExecutorVerifier"]
```

## 2. One sample: generate → parse → verify

`strategies/base.py::generate_and_verify` produces one sample. Both strategies repeat this unit. Every failure ends in exactly one `error_type`, with an `error_source` of `model` or `harness`.

```mermaid
flowchart TD
    P["prompt"] --> GEN["LLM.generate<br/>temperature, max_new_tokens"]
    GEN --> RAW["raw response text"]
    RAW --> PARSE["parse_model_response<br/>regex: REASONING / CODE block / ANSWER"]

    PARSE --> HASCODE{"code block<br/>found?"}
    HASCODE -->|no| TRUNC{"generation cut off?<br/>truncated flag or unclosed fence"}
    TRUNC -->|yes| E_TRUNC["error: truncated"]
    TRUNC -->|no| E_NOCODE["error: no_code"]

    HASCODE -->|yes| SYN{"ast.parse ok?"}
    SYN -->|no| E_SYN["error: syntax_error"]
    SYN -->|yes| REC["recover bare final expression<br/>if answer never assigned"]
    REC --> SAFE{"AST safety check<br/>only import math, no dunders,<br/>no open / eval / exec"}
    SAFE -->|reject| E_SAFE["error: safety_reject"]
    SAFE -->|ok| EXEC["run in subprocess<br/>python -I -S, empty env, timeout,<br/>CPU and memory limits"]

    EXEC --> RES{"outcome"}
    RES -->|"wall-clock or CPU limit"| E_TO["error: timeout"]
    RES -->|"no result file, crash"| E_HARN["error: harness_error<br/>(source = harness)"]
    RES -->|"code raised"| E_RT["error: runtime_error"]
    RES -->|"answer never assigned"| E_NOANS["error: no_answer_var"]
    RES -->|"answer not a finite number"| E_NN["error: non_numeric"]
    RES -->|"numeric answer"| OK["success: answer = float"]

    OK --> CMP["matches_gold<br/>tolerance, match_mode"]
    CMP --> SOL["Solution<br/>raw_response, reasoning, code,<br/>stated_answer, generation, verification"]
    E_TRUNC --> SOL
    E_NOCODE --> SOL
    E_SYN --> SOL
    E_SAFE --> SOL
    E_TO --> SOL
    E_HARN --> SOL
    E_RT --> SOL
    E_NOANS --> SOL
    E_NN --> SOL
```

## 3. Strategies

Both implement `InferenceStrategy.run`. They differ only in how many samples they draw and how they pick the final answer.

```mermaid
flowchart LR
    Q["question + prompt"] --> S{"strategy.name"}

    S -->|greedy| G1["1 sample<br/>temperature = 0"]
    G1 --> G2["Solution"]
    G2 --> G3["final_answer = its answer<br/>(None if it failed)"]

    S -->|sampling| M1["N independent samples<br/>temperature from config"]
    M1 --> M2["Solution 1"]
    M1 --> M3["Solution 2"]
    M1 --> M4["... Solution N"]
    M2 --> M5["majority_vote<br/>(see diagram 4)"]
    M3 --> M5
    M4 --> M5
    M5 --> M6["final_answer"]

    G3 --> R["InferenceResult<br/>correct = verifier.matches(final_answer, gold)<br/>model_calls, tokens, latency summed over samples"]
    M6 --> R
```

Cost grows with N. `model_calls`, tokens, and latency are summed across all samples; this sum is the x-axis of the accuracy-vs-compute curve.

## 4. Majority vote

`strategies/sampling.py::majority_vote` and `verifiers/matching.py::vote_groups` pick the final answer. Only samples that executed successfully get a vote; failed samples are ignored.

```mermaid
flowchart TD
    A["N Solutions"] --> B["keep successful answers only"]
    B --> C{"any left?"}
    C -->|no| NONE["final_answer = None<br/>(counted incorrect)"]
    C -->|yes| D["cluster: sort values, greedy one pass<br/>join a cluster if within tolerance<br/>of its last member"]
    D --> E{"match_mode"}
    E -->|strict| G["groups = clusters"]
    E -->|percent_scale| F["also merge clusters ~100x apart<br/>e.g. 0.935 and 93.5"]
    F --> G
    G --> H["pick group with most votes<br/>tie: earliest-sampled group wins"]
    H --> I["final_answer = value of that<br/>group's largest cluster"]
    I --> J["verifier.matches(final_answer, gold)<br/>same tolerance and match_mode as single samples"]
```

## 5. Swappable parts

The architecture has four seams, each an abstract class with one method to implement. `Evaluator` only consumes `InferenceResult`, so it never depends on which strategy ran. Register new datasets and strategies in `runner.py` (`build_task`, `build_strategy`).

```mermaid
classDiagram
    class Task {
        <<abstract>>
        +load() list~FinancialQuestion~
        +build_prompt(question) str
    }
    class LLM {
        <<abstract>>
        +generate(prompt, temperature, max_new_tokens) GenerationResult
    }
    class InferenceStrategy {
        <<abstract>>
        +run(question, model, verifier, build_prompt) InferenceResult
    }
    class Verifier {
        <<abstract>>
        +match_mode
        +verify(code, question) VerificationResult
        +matches(answer, question) bool
    }

    Task <|-- FinQATask
    LLM <|-- LocalLLM : Transformers
    LLM <|-- MLXLLM : Apple Silicon
    InferenceStrategy <|-- GreedyStrategy : N = 1
    InferenceStrategy <|-- SamplingStrategy : N samples + vote
    Verifier <|-- PythonExecutorVerifier

    InferenceStrategy ..> LLM : generates with
    InferenceStrategy ..> Verifier : verifies with
    InferenceStrategy ..> Task : prompt from build_prompt
    InferenceStrategy ..> InferenceResult : returns
    Evaluator ..> InferenceResult : consumes
```
