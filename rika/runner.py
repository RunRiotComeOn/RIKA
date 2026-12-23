"""Task and trajectory runner utilities."""
from __future__ import annotations
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
from typing import Any, Iterable, Protocol

from .engine import RIKA
from .models import Trajectory
from .state import atomic_write


class TaskSolver(Protocol):
    def solve(self, task: Any, knowledge: str) -> Trajectory: ...


class PlaceholderSolver:
    def solve(self, task: Any, knowledge: str) -> Trajectory:
        raise NotImplementedError("Connect your environment/task agent here; see docs/interfaces.md")


def save_update(rika: RIKA, report, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rika.state.save(output / "state.json")
    atomic_write(output / "knowledge.md", rika.state.render())
    atomic_write(output / f"batch-{report.batch:04d}.json",
                 json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n")


def run_tasks(tasks: Iterable[Any], solver: TaskSolver, rika: RIKA,
              output: str | Path | None = None):
    iterator = iter(tasks)
    reports = []
    while batch_tasks := list(islice(iterator, rika.state.config.batch_size)):
        knowledge = rika.state.render()
        trajectories = [solver.solve(task, knowledge) for task in batch_tasks]
        report = rika.update(trajectories)
        if output is not None:
            save_update(rika, report, Path(output))
        reports.append(report)
    return reports


def read_trajectories(path: str | Path) -> Iterable[Trajectory]:
    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield Trajectory(**json.loads(line))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc


def learn_trajectories(trajectories: Iterable[Trajectory], rika: RIKA,
                       output: str | Path):
    iterator = iter(trajectories)
    while batch := list(islice(iterator, rika.state.config.batch_size)):
        report = rika.update(batch)
        save_update(rika, report, Path(output))
        yield report
