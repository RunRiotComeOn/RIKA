"""RIKA Algorithm 1: model semantics with transactional programmatic state transitions."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import re
from typing import Protocol

from .models import (Candidate, Config, EvidenceVote, Judgment, Kind, Relation,
                     Route, RouteDecision, Trajectory, require, to_data)
from .state import KnowledgeState, StoredClaim


class Components(Protocol):
    def extract(self, kind: Kind, batch: list[Trajectory], parents: list[Candidate]) -> list[Candidate]: ...
    def atomize(self, item: Candidate, batch: list[Trajectory]) -> list[Candidate]: ...
    def route(self, atom: Candidate, batch: list[Trajectory]) -> RouteDecision: ...
    def judge(self, pairs: list[tuple[dict, dict]]) -> list[Judgment]: ...
    def evidence(self, batch: list[Trajectory], atoms: list[Candidate],
                 state: KnowledgeState, aliases: dict[str, str]) -> list[EvidenceVote]: ...


@dataclass
class UpdateReport:
    batch: int
    extracted: int = 0
    atoms: int = 0
    excluded: list[str] = field(default_factory=list)
    withheld_relations: list[dict] = field(default_factory=list)
    ambiguous_evidence: list[dict] = field(default_factory=list)
    forgotten: list[str] = field(default_factory=list)
    admitted: list[str] = field(default_factory=list)
    counts: dict[str, dict] = field(default_factory=dict)


class RIKA:
    def __init__(self, components: Components, config: Config | None = None,
                 state: KnowledgeState | None = None):
        require(state is None or config is None or config == state.config,
                "checkpoint config differs; create a new run for changed settings")
        self.components = components
        self.state = state if state is not None else KnowledgeState(config or Config())

    def update(self, batch: list[Trajectory]) -> UpdateReport:
        require(bool(batch), "empty updates are not completed batches")
        require(len(batch) <= self.state.config.batch_size, "batch exceeds configured size")
        trajectories = {t.id: t for t in batch}
        require(len(trajectories) == len(batch), "duplicate trajectory IDs in batch")
        require(not (set(trajectories) & self.state.observations.keys()),
                "trajectory already processed: no replay or double counting")
        work = deepcopy(self.state)
        j = work.batch + 1
        report = UpdateReport(j)
        extracted: dict[str, Candidate] = {}
        by_kind: dict[Kind, list[Candidate]] = {}
        for kind in (Kind.FACTUAL, Kind.PROCEDURAL, Kind.CONCEPTUAL, Kind.METACOGNITIVE):
            parent_kind = {Kind.CONCEPTUAL: Kind.FACTUAL,
                           Kind.METACOGNITIVE: Kind.PROCEDURAL}.get(kind)
            parents = by_kind.get(parent_kind, [])
            items = self.components.extract(kind, batch, parents)
            for item in items:
                item.validate(trajectories)
                require(item.type == kind, "extractor returned wrong knowledge type")
                require(item.id not in extracted, "extraction IDs must be unique within batch")
                require(item.extraction_id is None, "extractor cannot set atom lineage")
                if parent_kind:
                    require(bool(item.parent_ids) and set(item.parent_ids) <= {p.id for p in parents},
                            "second-order knowledge must cite the corresponding first-order parents")
                else:
                    require(not item.parent_ids, "first-order knowledge cannot have parents")
                extracted[item.id] = item
                work.lineage[f"b{j}:{item.id}"] = self._qualified(item, j)
            by_kind[kind] = items
        report.extracted = len(extracted)
        extracted_items = list(extracted.values())
        workers = max(1, int(getattr(self.components, "max_workers", 1) or 1))
        if hasattr(self.components, "atomize_batch"):
            atomized_lists = self.components.atomize_batch(extracted_items, batch)
        elif workers > 1 and len(extracted_items) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(extracted_items))) as pool:
                atomized_lists = list(pool.map(lambda it: self.components.atomize(it, batch), extracted_items))
        else:
            atomized_lists = [self.components.atomize(it, batch) for it in extracted_items]

        validated_atoms: list[Candidate] = []
        atom_ids: set[str] = set()
        for item, raw_atoms in zip(extracted_items, atomized_lists):
            source_spans = {(s.trajectory_id, s.feedback_id) for s in item.evidence_spans}
            for atom in raw_atoms:
                atom.validate(trajectories)
                require(atom.id not in atom_ids, "atom IDs must be unique within batch")
                atom_ids.add(atom.id)
                require(atom.id not in work.claims, "atom ID collides with canonical ID")
                require(not re.fullmatch(r"v\d+", atom.id), "v<digits> IDs are reserved for canonical claims")
                require(atom.type == item.type and atom.extraction_id == item.id,
                        "atomizer must preserve type and extraction lineage")
                require(set(atom.parent_ids) <= set(item.parent_ids) and
                        (not item.parent_ids or bool(atom.parent_ids)), "atom lost parent lineage")
                require(set(atom.source_trajectories) <= set(item.source_trajectories),
                        "atom introduced a new source trajectory")
                require(all((s.trajectory_id, s.feedback_id) in source_spans
                            for s in atom.evidence_spans), "atom introduced uncited feedback")
                validated_atoms.append(atom)

        if hasattr(self.components, "route_batch"):
            decisions = self.components.route_batch(validated_atoms, batch)
        elif workers > 1 and len(validated_atoms) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(validated_atoms))) as pool:
                decisions = list(pool.map(lambda a: self.components.route(a, batch), validated_atoms))
        else:
            decisions = [self.components.route(a, batch) for a in validated_atoms]

        atoms, routes = [], {}
        for atom, decision in zip(validated_atoms, decisions):
            require(decision.atom_id == atom.id and bool(decision.justification.strip()),
                    "invalid routing response")
            if decision.route is None:
                report.excluded.append(atom.id)
                continue
            require(bool(decision.witness_spans), "route requires a feedback witness")
            for s in decision.witness_spans:
                s.validate(trajectories)
                require(s.trajectory_id in atom.source_trajectories,
                        "router witness is outside atom provenance")
            atoms.append(atom)
            routes[atom.id] = decision
        report.atoms = len(atoms)
        pairs = [(to_data(a), c.public_record()) for a in atoms for c in work.claims.values()]
        pairs += [(to_data(a), to_data(b)) for i, a in enumerate(atoms) for b in atoms[:i]]
        judgments = self.components.judge(pairs) if pairs else []
        expected = {(a["id"], b["id"]) for a, b in pairs}
        actual = [(r.new_id, r.stored_id) for r in judgments]
        require(len(actual) == len(set(actual)) and set(actual) == expected,
                "relation judge must return exactly one judgment per requested pair")
        aliases = self._integrate(work, atoms, routes, judgments, j, report)
        votes = self.components.evidence(batch, atoms, work, aliases) if work.claims else []
        self._accumulate(work, votes, trajectories, aliases, j, report)
        for cid, claim in list(work.claims.items()):
            if claim.admitted(work.config):
                claim.below_threshold_batches = 0
            else:
                claim.below_threshold_batches += 1
            if claim.below_threshold_batches >= work.config.forgetting_window:
                report.forgotten.append(cid)
                del work.claims[cid]
        forgotten = set(report.forgotten)
        work.edges = {(a, b) for a, b in work.edges if a not in forgotten and b not in forgotten}
        work.relations = [r for r in work.relations if
                          r["source"] not in forgotten and r["target"] not in forgotten]
        work.prune_lineage()
        work.observations.update({t.id: {"batch": j, "sha256": t.digest} for t in batch})
        work.batch = j
        report.admitted = sorted(c.id for c in work.claims.values() if c.admitted(work.config))
        self.state = work
        return report

    @staticmethod
    def _qualified(item: Candidate, batch: int) -> dict:
        d = to_data(item)
        d["id"] = f"b{batch}:{item.id}"
        d["parent_ids"] = [f"b{batch}:{p}" for p in item.parent_ids]
        if item.extraction_id:
            d["extraction_id"] = f"b{batch}:{item.extraction_id}"
        d["batch"] = batch
        return d

    def _integrate(self, state, atoms, routes, judgments, j, report):
        aliases = {cid: cid for cid in state.claims}
        for atom in atoms:
            cid = state.allocate()
            aliases[atom.id] = cid
            decision = routes[atom.id]
            state.claims[cid] = StoredClaim(
                cid, atom.type, atom.claim, atom.scope, decision.route, j,
                aliases=[f"b{j}:{atom.id}"], provenance=[self._qualified(atom, j)],
                route_history=[{"batch": j, **to_data(decision)}])

        def merge(left, right):
            if left == right:
                return
            keep, drop = sorted([left, right], key=lambda x: (state.claims[x].created_batch, x))
            a, b = state.claims[keep], state.claims[drop]
            a.route = Route.DEFERRED if Route.DEFERRED in (a.route, b.route) else Route.IMMEDIATE
            a.aliases = sorted(set(a.aliases + b.aliases))
            a.provenance.extend(b.provenance)
            a.route_history.extend(b.route_history)
            for tid, evidence in b.evidence.items():
                if tid in a.evidence and a.evidence[tid]["sign"] != evidence["sign"]:
                    a.evidence[tid] = {**a.evidence[tid], "sign": 0, "ambiguous": True}
                else:
                    a.evidence.setdefault(tid, evidence)
            a.last_evidence_batch = max(filter(lambda x: x is not None,
                [a.last_evidence_batch, b.last_evidence_batch]), default=None)
            a.below_threshold_batches = max(a.below_threshold_batches, b.below_threshold_batches)
            for key, value in list(aliases.items()):
                if value == drop:
                    aliases[key] = keep
            def rewire(x): return keep if x == drop else x
            state.edges = {(rewire(x), rewire(y)) for x, y in state.edges if rewire(x) != rewire(y)}
            for r in state.relations:
                r["source"], r["target"] = rewire(r["source"]), rewire(r["target"])
            state.relations = [r for r in state.relations if r["source"] != r["target"]]
            del state.claims[drop]
            a.batch_counts = {}
            for evidence in a.evidence.values():
                counts = a.batch_counts.setdefault(str(evidence["batch"]), {"support": 0, "opposition": 0})
                if evidence["sign"]:
                    counts["support" if evidence["sign"] > 0 else "opposition"] += 1

        valid = []
        exclusive = {Relation.EQUIVALENT, Relation.INDEPENDENT}
        for judgment in judgments:
            rels = set(judgment.relations)
            bad = (not rels or len(rels) != len(judgment.relations) or
                   (bool(rels & exclusive) and len(rels) > 1) or
                   {Relation.SPECIALIZE, Relation.GENERALIZE} <= rels or
                   (Relation.CONTRADICT in rels and bool(rels & {Relation.SPECIALIZE, Relation.GENERALIZE})))
            if bad or not judgment.rationale.strip():
                report.withheld_relations.append(to_data(judgment))
                continue
            if Relation.CONTRADICT in rels and not judgment.overlap_scope.strip():
                report.withheld_relations.append(to_data(judgment))
                continue
            valid.append(judgment)
            if Relation.EQUIVALENT in rels:
                merge(aliases[judgment.new_id], aliases[judgment.stored_id])
        old_edges = sorted(state.edges)
        state.edges.clear()
        for a, b in old_edges:
            if not state.add_edge(a, b):
                report.withheld_relations.append({"source": a, "target": b, "reason": "cycle after merge"})
        for judgment in valid:
            a, b = aliases[judgment.new_id], aliases[judgment.stored_id]
            if a == b:
                continue
            for relation in judgment.relations:
                if relation in {Relation.EQUIVALENT, Relation.INDEPENDENT}:
                    continue
                edge = (a, b) if relation == Relation.SPECIALIZE else (b, a)
                if relation in {Relation.SPECIALIZE, Relation.GENERALIZE} and not state.add_edge(*edge):
                    report.withheld_relations.append({**to_data(judgment), "reason": "entailment cycle"})
                    continue
                state.relations.append({"source": a, "target": b, "relation": relation.value,
                                        "batch": j, "judgment": to_data(judgment)})
        return aliases

    def _accumulate(self, state, votes, trajectories, aliases, batch, report):
        buckets = {}
        for vote in votes:
            require(type(vote.sign) is int and vote.sign in (-1, 1), "evidence sign must be +/-1")
            require(bool(vote.rationale.strip()), "evidence requires rationale")
            vote.span.validate(trajectories)
            cid = aliases.get(vote.claim_id, vote.claim_id)
            require(cid in state.claims, "evidence targets unknown claim")
            targets = {cid}
            if vote.sign > 0:
                targets |= state.reachable(cid)
            else:
                basis = aliases.get(vote.basis_id, vote.basis_id)
                require(basis in state.claims and any(
                    r["relation"] == Relation.CONTRADICT.value and
                    {r["source"], r["target"]} == {cid, basis} for r in state.relations),
                    "opposition requires an explicit contradictory basis claim")
                require(any(p["batch"] == batch and vote.span.trajectory_id in p["source_trajectories"]
                            for p in state.claims[basis].provenance),
                        "opposing basis must be freshly grounded in this trajectory")
            for target in targets:
                buckets.setdefault((target, vote.span.trajectory_id), []).append(vote)
        for (cid, tid), items in buckets.items():
            claim = state.claims[cid]
            if tid in claim.evidence:
                continue
            signs = {v.sign for v in items}
            if len(signs) > 1:
                report.ambiguous_evidence.append({"claim_id": cid, "trajectory_id": tid})
                sign = 0
            else:
                sign = signs.pop()
            claim.evidence[tid] = {"batch": batch, "sign": sign,
                                   "witnesses": [to_data(v) for v in items]}
            if sign:
                claim.last_evidence_batch = batch
        for cid, claim in state.claims.items():
            signs = [v["sign"] for v in claim.evidence.values() if v["batch"] == batch]
            counts = {"support": signs.count(1), "opposition": signs.count(-1)}
            claim.batch_counts[str(batch)] = counts
            report.counts[cid] = {**counts, "net": claim.effective_score(state.config)}
