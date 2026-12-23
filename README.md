# RIKA

**Reliable Knowledge Acquisition for Continual Learning Agents**

RIKA is a lightweight, zero-dependency Python library for turning agent trajectories into structured, feedback-grounded knowledge. It combines hierarchical extraction with evidence-gated admission, revision, and forgetting.

## Requirements

- Python 3.10+
- Standard library only (no third-party dependencies required)

## Configuration

Copy `.env.example` to `.env` (or export the variables in your shell):

```bash
# OpenAI or any OpenAI-compatible endpoint
export RIKA_API_KEY="your-api-key"

# Or OpenRouter
export OPENROUTER_API_KEY="your-openrouter-key"
```

## Quick Start

```python
from rika import Config, RIKA, Trajectory
from rika.components import LLMComponents
from rika.llm import ChatJSONClient

# OpenAI-compatible client (or ChatJSONClient.for_openrouter("google/gemini-3-flash-preview"))
client = ChatJSONClient(model="gpt-5", api_key_env="RIKA_API_KEY")
learner = RIKA(LLMComponents(client), config=Config(batch_size=5))

batch = [
    Trajectory(
        id="ep-001",
        task="Query active users",
        feedback={"tool_out": "ERROR: column 'active' does not exist; available: is_active, status"},
        context=[{"role": "assistant", "action": "SELECT count(*) FROM users WHERE active = 1"}],
    ),
]

report = learner.update(batch)

# Render all admitted knowledge for injection into future episodes
knowledge_md = learner.state.render()
print(knowledge_md)

# Persist and resume state
learner.state.save("outputs/state.json")
```

For online continual learning loops, implement `TaskSolver.solve(task, knowledge) -> Trajectory` and call `rika.runner.run_tasks(tasks, solver, learner, output="outputs/run")`.

## How It Works

1. **Hierarchical Extraction** — Factual and procedural knowledge are extracted from the current batch; conceptual knowledge synthesizes factual items, and metacognitive knowledge synthesizes procedural items.
2. **Atomization & Provenance** — Extracted items are decomposed into self-contained atomic claims with exact substring feedback citations (`[start, end)` Unicode offsets) and explicit scopes.
3. **Admission Routing** — Directly established claims take the `immediate` route (threshold ≥ 1); feedback-grounded inferences take the `deferred` route (threshold ≥ `deferred_threshold`); ungrounded or non-reusable claims are rejected.
4. **Relation Judgment & Graph Integration** — New claims are compared against stored claims and each other (`Equivalent`, `Specialize`, `Generalize`, `Contradict`, `Overlap`, `Independent`), merging equivalents and maintaining an acyclic entailment DAG.
5. **Evidence Accumulation & Forgetting** — Each trajectory contributes at most one signed unit (`+1` / `-1`) per canonical claim, with sequential per-batch upper capping (`immediate_max_score`, `deferred_max_score`). Support propagates upward through entailment; opposition requires a freshly grounded contradictory claim. Claims below threshold for `forgetting_window` consecutive batches are forgotten.
6. **Transactional State & Checkpoints** — Updates commit atomically in memory only after full validation, and `state.json` is written atomically.

## Customizing Prompts

See `rika/prompts.py` for all extraction, atomization, routing, relation, and evidence prompts. Because different models can interpret the same instructions differently, you may want to customize these prompts (for example, by adding few-shot examples) for your target model or domain.

## Project Structure

| File | Description |
|---|---|
| `rika/models.py` | Core data contracts (`Config`, `Trajectory`, `FeedbackSpan`, `Candidate`, `RouteDecision`, `Judgment`, `EvidenceVote`) |
| `rika/prompts.py` | Domain-agnostic prompts for extraction, atomization, routing, relations, and evidence |
| `rika/llm.py` | Stdlib OpenAI-compatible & OpenRouter JSON chat client with retries and optional logging |
| `rika/components.py` | LLM-backed semantic components with span alignment and batched atomization/routing |
| `rika/engine.py` | Transactional `RIKA.update()` state machine (integration, merging, evidence, forgetting) |
| `rika/state.py` | Persistent `KnowledgeState`, entailment DAG, Markdown rendering, and atomic checkpoints |
| `rika/runner.py` | `TaskSolver` protocol, online `run_tasks`, and offline JSONL helpers |
| `.env.example` | Environment variable template |
| `LICENSE` | MIT + NO CLAUDE License (MITNC-1.0) |

## License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** — see [LICENSE](LICENSE) for details.

Thanks to [The Shop (`the-shop/mitnc`)](https://github.com/the-shop/mitnc) for creating and publishing the MITNC-1.0 license.
