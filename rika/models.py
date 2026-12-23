"""Explicit data contracts. Offsets use Python Unicode code points, end-exclusive."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any


class Kind(str, Enum):
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    CONCEPTUAL = "conceptual"
    METACOGNITIVE = "metacognitive"


class Route(str, Enum):
    IMMEDIATE = "immediate"
    DEFERRED = "deferred"


class Relation(str, Enum):
    EQUIVALENT = "Equivalent"
    SPECIALIZE = "Specialize"
    GENERALIZE = "Generalize"
    CONTRADICT = "Contradict"
    OVERLAP = "Overlap"
    INDEPENDENT = "Independent"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def to_data(value: Any) -> Any:
    return json.loads(json.dumps(asdict(value), ensure_ascii=False))


@dataclass(frozen=True)
class Config:
    batch_size: int = 5
    deferred_threshold: int = 3
    forgetting_window: int = 3
    immediate_max_score: int | None = 2
    deferred_max_score: int | None = 5

    def __post_init__(self):
        for key in ("batch_size", "deferred_threshold", "forgetting_window"):
            value = getattr(self, key)
            require(type(value) is int and value > 0, f"{key} must be a positive integer")
        if self.immediate_max_score is not None:
            require(
                type(self.immediate_max_score) is int and self.immediate_max_score >= 1,
                "immediate_max_score must be an integer >= 1 or None",
            )
        if self.deferred_max_score is not None:
            require(
                type(self.deferred_max_score) is int
                and self.deferred_max_score >= self.deferred_threshold,
                "deferred_max_score must be an integer >= deferred_threshold or None",
            )

    def max_score_for(self, route: Route) -> int | None:
        return self.immediate_max_score if route == Route.IMMEDIATE else self.deferred_max_score


@dataclass(frozen=True)
class Trajectory:
    id: str
    task: str
    feedback: dict[str, str]
    context: list[dict[str, Any]] = field(default_factory=list)
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        require(isinstance(self.id, str) and bool(self.id), "trajectory ID is required")
        require(isinstance(self.task, str), "task must be text")
        require(isinstance(self.feedback, dict) and all(
            isinstance(k, str) and k and isinstance(v, str)
            for k, v in self.feedback.items()), "feedback must map span IDs to text")

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(to_data(self), sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class FeedbackSpan:
    trajectory_id: str
    feedback_id: str
    start: int
    end: int
    quote: str

    def validate(self, trajectories: dict[str, Trajectory]) -> None:
        require(self.trajectory_id in trajectories, "unknown/current-batch-only trajectory")
        feedback = trajectories[self.trajectory_id].feedback
        require(self.feedback_id in feedback, "citation must reference environment feedback")
        text = feedback[self.feedback_id]
        require(type(self.start) is int and type(self.end) is int and
                0 <= self.start < self.end <= len(text), "invalid feedback offsets")
        require(text[self.start:self.end] == self.quote, "feedback quote does not match offsets")


@dataclass(frozen=True)
class Candidate:
    id: str
    type: Kind
    claim: str
    scope: str
    source_trajectories: list[str]
    evidence_spans: list[FeedbackSpan]
    grounding_type: str
    grounding_explanation: str
    parent_ids: list[str] = field(default_factory=list)
    extraction_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Candidate:
        d = dict(data)
        d["type"] = Kind(d["type"])
        d["evidence_spans"] = [FeedbackSpan(**s) for s in d["evidence_spans"]]
        return cls(**d)

    def validate(self, trajectories: dict[str, Trajectory]) -> None:
        require(all(isinstance(x, str) and x.strip() for x in
                    [self.id, self.claim, self.scope, self.grounding_explanation]),
                "claim ID, text, scope and grounding explanation are required")
        require(self.grounding_type in {"direct", "indirect"}, "invalid grounding type")
        require(bool(self.evidence_spans), "ungrounded claim has no feedback spans")
        for span in self.evidence_spans:
            span.validate(trajectories)
        require(set(self.source_trajectories) ==
                {s.trajectory_id for s in self.evidence_spans}, "source IDs must match citations")
        require(len(set(self.parent_ids)) == len(self.parent_ids), "duplicate parent IDs")


@dataclass(frozen=True)
class RouteDecision:
    atom_id: str
    route: Route | None
    witness_spans: list[FeedbackSpan]
    justification: str

    @classmethod
    def from_dict(cls, data: dict) -> RouteDecision:
        raw_route = data.get("route")
        if isinstance(raw_route, str):
            cleaned = raw_route.strip().lower()
            raw_route = None if cleaned in {"", "null", "none"} else cleaned
        return cls(data["atom_id"], Route(raw_route) if raw_route is not None else None,
                   [FeedbackSpan(**s) for s in data["witness_spans"]], data["justification"])


@dataclass(frozen=True)
class Judgment:
    new_id: str
    stored_id: str
    relations: list[Relation]
    rationale: str
    overlap_scope: str = ""
    entailment_direction: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Judgment:
        d = dict(data)
        d["relations"] = [Relation(r) for r in d["relations"]]
        ed = d.get("entailment_direction")
        if isinstance(ed, str) and ed.strip().lower() in {"", "null", "none"}:
            d["entailment_direction"] = None
        return cls(**d)


@dataclass(frozen=True)
class EvidenceVote:
    claim_id: str
    sign: int
    span: FeedbackSpan
    rationale: str
    basis_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> EvidenceVote:
        d = dict(data)
        d["span"] = FeedbackSpan(**d["span"])
        return cls(**d)
