"""Auditable state, atomic checkpoints and deterministic context rendering."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import tempfile

from .models import Config, Kind, Route, require


@dataclass
class StoredClaim:
    id: str
    type: Kind
    claim: str
    scope: str
    route: Route
    created_batch: int
    last_evidence_batch: int | None = None
    below_threshold_batches: int = 0
    aliases: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    route_history: list[dict] = field(default_factory=list)
    evidence: dict[str, dict] = field(default_factory=dict)
    batch_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def score(self) -> int:
        return sum(item["sign"] for item in self.evidence.values())

    def effective_score(self, config: Config) -> int:
        cap = config.max_score_for(self.route)
        if cap is None:
            return self.score
        by_batch: dict[int, int] = {}
        for item in self.evidence.values():
            batch = int(item["batch"])
            by_batch[batch] = by_batch.get(batch, 0) + int(item["sign"])
        total = 0
        for batch in sorted(by_batch):
            total += by_batch[batch]
            if total > cap:
                total = cap
        return total

    def threshold(self, config: Config) -> int:
        return 1 if self.route == Route.IMMEDIATE else config.deferred_threshold

    def admitted(self, config: Config) -> bool:
        return self.effective_score(config) >= self.threshold(config)

    def public_record(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "type", "claim", "scope")}


@dataclass
class KnowledgeState:
    config: Config = field(default_factory=Config)
    batch: int = 0
    claims: dict[str, StoredClaim] = field(default_factory=dict)
    edges: set[tuple[str, str]] = field(default_factory=set)
    relations: list[dict] = field(default_factory=list)
    observations: dict[str, dict] = field(default_factory=dict)
    lineage: dict[str, dict] = field(default_factory=dict)
    next_id: int = 1

    def allocate(self) -> str:
        result = f"v{self.next_id:06d}"
        self.next_id += 1
        return result

    def reachable(self, source: str) -> set[str]:
        seen, stack = set(), [source]
        while stack:
            node = stack.pop()
            for a, b in self.edges:
                if a == node and b not in seen:
                    seen.add(b)
                    stack.append(b)
        return seen

    def add_edge(self, specific: str, general: str) -> bool:
        if specific == general or specific in self.reachable(general):
            return False
        self.edges.add((specific, general))
        return True

    def render(self) -> str:
        sections = []
        for kind in (Kind.FACTUAL, Kind.CONCEPTUAL, Kind.PROCEDURAL, Kind.METACOGNITIVE):
            items = sorted((c for c in self.claims.values()
                            if c.type == kind and c.admitted(self.config)),
                           key=lambda c: (c.created_batch, c.id))
            if items:
                bullets = [f"- {c.claim}\n  Scope: {c.scope}" for c in items]
                sections.append(f"## {kind.value.title()} knowledge\n\n" + "\n".join(bullets))
        return "\n\n".join(sections) + ("\n" if sections else "")

    def prune_lineage(self) -> None:
        needed = set()
        def visit(item_id):
            if item_id in needed or item_id not in self.lineage:
                return
            needed.add(item_id)
            for parent in self.lineage[item_id].get("parent_ids", []):
                visit(parent)
        for claim in self.claims.values():
            for p in claim.provenance:
                if p.get("extraction_id"):
                    visit(p["extraction_id"])
                for parent in p.get("parent_ids", []):
                    visit(parent)
        self.lineage = {k: v for k, v in self.lineage.items() if k in needed}

    def to_dict(self) -> dict:
        return {"schema_version": 1, "config": asdict(self.config), "batch": self.batch,
                "next_id": self.next_id,
                "claims": {k: asdict(v) for k, v in self.claims.items()},
                "edges": sorted(self.edges), "relations": self.relations,
                "observations": self.observations, "lineage": self.lineage}

    @classmethod
    def from_dict(cls, data: dict) -> KnowledgeState:
        require(data["schema_version"] == 1, "unsupported checkpoint schema")
        state = cls(config=Config(**data["config"]), batch=data["batch"],
                    next_id=data["next_id"], relations=data["relations"],
                    observations=data["observations"], lineage=data["lineage"])
        for key, value in data["claims"].items():
            value = dict(value)
            value["type"], value["route"] = Kind(value["type"]), Route(value["route"])
            require(key == value["id"], "checkpoint claim ID mismatch")
            state.claims[key] = StoredClaim(**value)
        for a, b in data["edges"]:
            require(a in state.claims and b in state.claims, "dangling entailment edge")
            require(state.add_edge(a, b), "cyclic checkpoint")
        return state

    def save(self, path: str | Path) -> None:
        atomic_write(Path(path), json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeState:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
