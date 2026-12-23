"""Model-based semantic components for RIKA."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import re

from . import prompts
from .llm import JSONClient
from .models import (
    Candidate,
    EvidenceVote,
    FeedbackSpan,
    Judgment,
    Kind,
    Relation,
    RouteDecision,
    Trajectory,
    require,
    to_data,
)


def _align_span(span: FeedbackSpan, trajectories: dict[str, Trajectory]) -> FeedbackSpan | None:
    traj = trajectories.get(span.trajectory_id)
    if traj is None:
        return None
    text = traj.feedback.get(span.feedback_id)
    if text is None or not span.quote:
        return None
    if (
        isinstance(span.start, int)
        and isinstance(span.end, int)
        and 0 <= span.start < span.end <= len(text)
        and text[span.start:span.end] == span.quote
    ):
        return span
    best_idx = -1
    best_dist: int | None = None
    search_from = 0
    reported = span.start if isinstance(span.start, int) else 0
    while True:
        idx = text.find(span.quote, search_from)
        if idx == -1:
            break
        dist = abs(idx - reported)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = idx
        search_from = idx + 1
    if best_idx != -1:
        return FeedbackSpan(
            span.trajectory_id,
            span.feedback_id,
            best_idx,
            best_idx + len(span.quote),
            span.quote,
        )
    return None


def _normalize_candidate(
    candidate: Candidate,
    trajectories: dict[str, Trajectory],
    *,
    expected_kind: Kind,
    allowed_parent_ids: set[str] | None = None,
    fallback_parent_ids: list[str] | None = None,
    allowed_span_keys: set[tuple[str, str]] | None = None,
    extraction_id: str | None = None,
) -> Candidate | None:
    if not (candidate.claim.strip() and candidate.scope.strip() and candidate.grounding_explanation.strip()):
        return None
    if candidate.grounding_type not in {"direct", "indirect"}:
        return None

    aligned_spans: list[FeedbackSpan] = []
    for s in candidate.evidence_spans:
        if allowed_span_keys is not None and (s.trajectory_id, s.feedback_id) not in allowed_span_keys:
            continue
        fixed = _align_span(s, trajectories)
        if fixed is not None:
            aligned_spans.append(fixed)
    if not aligned_spans:
        return None

    source_trajectories = list(dict.fromkeys(s.trajectory_id for s in aligned_spans))
    dedup_parents = list(dict.fromkeys(candidate.parent_ids))
    if allowed_parent_ids is not None:
        dedup_parents = [p for p in dedup_parents if p in allowed_parent_ids]
        if allowed_parent_ids and not dedup_parents and fallback_parent_ids:
            dedup_parents = [p for p in fallback_parent_ids if p in allowed_parent_ids]
        if allowed_parent_ids and not dedup_parents:
            return None
    else:
        dedup_parents = []

    cid = candidate.id.strip()
    if not cid or re.fullmatch(r"v\d+", cid):
        cid = f"{expected_kind.value[0]}_{cid or 'item'}"

    return replace(
        candidate,
        id=cid,
        type=expected_kind,
        source_trajectories=source_trajectories,
        evidence_spans=aligned_spans,
        parent_ids=dedup_parents,
        extraction_id=extraction_id,
    )


class LLMComponents:
    def __init__(self, client: JSONClient, relation_chunk_size: int = 64,
                 evidence_chunk_size: int = 32, max_workers: int = 8,
                 atomize_chunk_size: int = 10, route_chunk_size: int = 16):
        require(relation_chunk_size > 0 and evidence_chunk_size > 0, "positive chunk sizes required")
        require(atomize_chunk_size > 0 and route_chunk_size > 0, "positive atomize/route chunk sizes required")
        require(max_workers > 0, "positive max_workers required")
        self.client = client
        self.relation_chunk_size = relation_chunk_size
        self.evidence_chunk_size = evidence_chunk_size
        self.atomize_chunk_size = atomize_chunk_size
        self.route_chunk_size = route_chunk_size
        self.max_workers = max_workers

    def extract(self, kind, batch, parents):
        if kind == Kind.FACTUAL:
            self._batch_seen_ids: set[str] = set()
        seen_batch = getattr(self, "_batch_seen_ids", set())
        trajectories = {t.id: t for t in batch}
        payload = {"trajectories": [to_data(t) for t in batch]}
        if kind == Kind.CONCEPTUAL:
            payload["factual_items"] = [to_data(p) for p in parents]
        elif kind == Kind.METACOGNITIVE:
            payload["procedural_items"] = [to_data(p) for p in parents]
        instruction = (prompts.COMMON + prompts.OBJECTIVES[kind.value] +
                       prompts.CANDIDATE_SCHEMA +
                       f'\nUse type="{kind.value}". Return {{"items":[...]}}.')
        result = self.client.complete("extract_" + kind.value, instruction, payload)
        allowed_parents = {p.id for p in parents} if kind in (Kind.CONCEPTUAL, Kind.METACOGNITIVE) else None
        if allowed_parents is not None and not allowed_parents:
            return []
        output: list[Candidate] = []
        seen_ids: set[str] = set()
        for raw in result.get("items", []):
            try:
                cand = Candidate.from_dict(raw)
            except Exception:
                continue
            norm = _normalize_candidate(
                cand,
                trajectories,
                expected_kind=kind,
                allowed_parent_ids=allowed_parents,
                extraction_id=None,
            )
            if norm is None:
                continue
            cid = norm.id
            if cid in seen_batch:
                cid = f"{kind.value[0]}_{cid}"
            suffix = 1
            while cid in seen_ids or cid in seen_batch:
                suffix += 1
                cid = f"{norm.id}_{suffix}"
            if cid != norm.id:
                norm = replace(norm, id=cid)
            seen_ids.add(norm.id)
            seen_batch.add(norm.id)
            output.append(norm)
        return output

    @staticmethod
    def _normalize_atoms_for_item(item: Candidate, raw_atoms: list, trajectories: dict[str, Trajectory]) -> list[Candidate]:
        allowed_parents = set(item.parent_ids) if item.parent_ids else None
        allowed_span_keys = {(s.trajectory_id, s.feedback_id) for s in item.evidence_spans}
        output: list[Candidate] = []
        seen_ids: set[str] = set()
        for raw in raw_atoms:
            try:
                atom = Candidate.from_dict(raw)
            except Exception:
                continue
            norm = _normalize_candidate(
                atom,
                trajectories,
                expected_kind=item.type,
                allowed_parent_ids=allowed_parents,
                fallback_parent_ids=list(item.parent_ids) if item.parent_ids else None,
                allowed_span_keys=allowed_span_keys,
                extraction_id=item.id,
            )
            if norm is None:
                continue
            aid = norm.id
            suffix = 1
            while aid in seen_ids or aid == item.id:
                suffix += 1
                aid = f"{item.id}_a{suffix}"
            if aid != norm.id:
                norm = replace(norm, id=aid)
            seen_ids.add(norm.id)
            output.append(norm)
        return output

    @staticmethod
    def _normalize_route_decision(atom: Candidate, result: dict, trajectories: dict[str, Trajectory]) -> RouteDecision:
        raw_spans = result.get("witness_spans") if isinstance(result.get("witness_spans"), list) else []
        clean_spans = []
        for s in raw_spans:
            if isinstance(s, dict):
                filtered = {k: s[k] for k in ("trajectory_id", "feedback_id", "start", "end", "quote") if k in s}
                if len(filtered) == 5:
                    clean_spans.append(filtered)
        sanitized = {
            "atom_id": atom.id,
            "route": result.get("route"),
            "witness_spans": clean_spans,
            "justification": str(result.get("justification") or "Routed based on cited feedback."),
        }
        decision = RouteDecision.from_dict(sanitized)
        valid_witnesses: list[FeedbackSpan] = []
        for s in decision.witness_spans:
            if s.trajectory_id not in atom.source_trajectories:
                continue
            fixed = _align_span(s, trajectories)
            if fixed is not None:
                valid_witnesses.append(fixed)
        if decision.route is not None and not valid_witnesses:
            valid_witnesses = list(atom.evidence_spans)
        justification = decision.justification.strip() or "Routed based on cited feedback."
        return RouteDecision(atom.id, decision.route, valid_witnesses, justification)

    def atomize(self, item, batch):
        trajectories = {t.id: t for t in batch}
        relevant = [t for t in batch if t.id in item.source_trajectories] or batch
        result = self.client.complete("atomize", prompts.COMMON + prompts.ATOMIZE,
                                      {"item": to_data(item), "trajectories": [to_data(t) for t in relevant]})
        return self._normalize_atoms_for_item(item, result.get("items", []), trajectories)

    def atomize_batch(self, items: list[Candidate], batch: list[Trajectory]) -> list[list[Candidate]]:
        if not items:
            return []
        if self.atomize_chunk_size == 1 or len(items) == 1:
            if self.max_workers > 1 and len(items) > 1:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(items))) as pool:
                    return list(pool.map(lambda it: self.atomize(it, batch), items))
            return [self.atomize(it, batch) for it in items]

        trajectories = {t.id: t for t in batch}
        ordered_indices = sorted(
            range(len(items)),
            key=lambda i: (tuple(sorted(items[i].source_trajectories)), i),
        )
        chunks = [
            ordered_indices[i:i + self.atomize_chunk_size]
            for i in range(0, len(ordered_indices), self.atomize_chunk_size)
        ]

        def _atomize_chunk(idxs: list[int]) -> list[tuple[int, list[Candidate]]]:
            chunk_items = [items[i] for i in idxs]
            rel_ids = {tid for it in chunk_items for tid in it.source_trajectories}
            relevant = [t for t in batch if t.id in rel_ids] or batch
            result = self.client.complete(
                "atomize",
                prompts.COMMON + prompts.ATOMIZE_BATCH,
                {"items": [to_data(it) for it in chunk_items],
                 "trajectories": [to_data(t) for t in relevant]},
            )
            by_ext: dict[str, list] = {}
            raw_results = result.get("results")
            if isinstance(raw_results, list):
                for entry in raw_results:
                    if isinstance(entry, dict) and isinstance(entry.get("extraction_id"), str):
                        eid = entry["extraction_id"]
                        sub = entry.get("items") if isinstance(entry.get("items"), list) else []
                        by_ext.setdefault(eid, []).extend(sub)
            elif isinstance(result.get("items"), list):
                for raw in result["items"]:
                    if isinstance(raw, dict) and isinstance(raw.get("extraction_id"), str):
                        by_ext.setdefault(raw["extraction_id"], []).append(raw)

            chunk_out: list[tuple[int, list[Candidate]]] = []
            for idx, it in zip(idxs, chunk_items):
                if it.id in by_ext:
                    atoms = self._normalize_atoms_for_item(it, by_ext[it.id], trajectories)
                else:
                    atoms = self.atomize(it, batch)
                chunk_out.append((idx, atoms))
            return chunk_out

        if self.max_workers == 1 or len(chunks) == 1:
            chunk_outputs = [_atomize_chunk(c) for c in chunks]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as pool:
                chunk_outputs = list(pool.map(_atomize_chunk, chunks))

        output: list[list[Candidate]] = [[] for _ in items]
        for pairs in chunk_outputs:
            for idx, atoms in pairs:
                output[idx] = atoms
        return output

    def route(self, atom, batch):
        trajectories = {t.id: t for t in batch}
        relevant = [t for t in batch if t.id in atom.source_trajectories] or batch
        last_exc: Exception | None = None
        for _ in range(3):
            result = self.client.complete("route", prompts.COMMON + prompts.ROUTE,
                                          {"atom": to_data(atom), "trajectories": [to_data(t) for t in relevant]})
            try:
                return self._normalize_route_decision(atom, result, trajectories)
            except (ValueError, KeyError, TypeError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def route_batch(self, atoms: list[Candidate], batch: list[Trajectory]) -> list[RouteDecision]:
        if not atoms:
            return []
        if self.route_chunk_size == 1 or len(atoms) == 1:
            if self.max_workers > 1 and len(atoms) > 1:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(atoms))) as pool:
                    return list(pool.map(lambda a: self.route(a, batch), atoms))
            return [self.route(a, batch) for a in atoms]

        trajectories = {t.id: t for t in batch}
        ordered_indices = sorted(
            range(len(atoms)),
            key=lambda i: (tuple(sorted(atoms[i].source_trajectories)), i),
        )
        chunks = [
            ordered_indices[i:i + self.route_chunk_size]
            for i in range(0, len(ordered_indices), self.route_chunk_size)
        ]

        def _route_chunk(idxs: list[int]) -> list[tuple[int, RouteDecision]]:
            chunk_atoms = [atoms[i] for i in idxs]
            rel_ids = {tid for a in chunk_atoms for tid in a.source_trajectories}
            relevant = [t for t in batch if t.id in rel_ids] or batch
            result = self.client.complete(
                "route",
                prompts.COMMON + prompts.ROUTE_BATCH,
                {"atoms": [to_data(a) for a in chunk_atoms],
                 "trajectories": [to_data(t) for t in relevant]},
            )
            by_atom: dict[str, dict] = {}
            raw_list = result.get("decisions") if isinstance(result.get("decisions"), list) else result.get("items")
            if isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, dict) and isinstance(entry.get("atom_id"), str):
                        by_atom.setdefault(entry["atom_id"], entry)

            chunk_out: list[tuple[int, RouteDecision]] = []
            for idx, atom in zip(idxs, chunk_atoms):
                if atom.id in by_atom:
                    try:
                        dec = self._normalize_route_decision(atom, by_atom[atom.id], trajectories)
                    except (ValueError, KeyError, TypeError):
                        dec = self.route(atom, batch)
                else:
                    dec = self.route(atom, batch)
                chunk_out.append((idx, dec))
            return chunk_out

        if self.max_workers == 1 or len(chunks) == 1:
            chunk_outputs = [_route_chunk(c) for c in chunks]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as pool:
                chunk_outputs = list(pool.map(_route_chunk, chunks))

        output: list[RouteDecision | None] = [None] * len(atoms)
        for pairs in chunk_outputs:
            for idx, dec in pairs:
                output[idx] = dec
        return [d for d in output if d is not None]

    def judge(self, pairs):
        chunks = [pairs[i:i+self.relation_chunk_size] for i in range(0, len(pairs), self.relation_chunk_size)]
        if not chunks:
            return []

        def _compact_claim(item: dict) -> dict:
            return {
                "type": item.get("type"),
                "claim": item.get("claim"),
                "scope": item.get("scope"),
            }

        def _judge_chunk(chunk):
            claims_map: dict[str, dict] = {}
            pair_refs: list[dict[str, str]] = []
            for a, b in chunk:
                aid, bid = a["id"], b["id"]
                if aid not in claims_map:
                    claims_map[aid] = _compact_claim(a)
                if bid not in claims_map:
                    claims_map[bid] = _compact_claim(b)
                pair_refs.append({"new_id": aid, "stored_id": bid})

            result = self.client.complete(
                "relations",
                prompts.COMMON + prompts.RELATIONS,
                {"claims": claims_map, "pairs": pair_refs},
            )
            by_pair: dict[tuple[str, str], Judgment] = {}
            for raw in result.get("judgments", []):
                try:
                    j = Judgment.from_dict(raw)
                except Exception:
                    continue
                by_pair.setdefault((j.new_id, j.stored_id), j)
            return [
                by_pair[(a["id"], b["id"])]
                if (a["id"], b["id"]) in by_pair
                else Judgment(a["id"], b["id"], [Relation.INDEPENDENT], "Independent (omitted).")
                for a, b in chunk
            ]

        if self.max_workers == 1 or len(chunks) == 1:
            chunk_results = [_judge_chunk(c) for c in chunks]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as pool:
                chunk_results = list(pool.map(_judge_chunk, chunks))
        output: list[Judgment] = []
        for items in chunk_results:
            output.extend(items)
        return output

    def evidence(self, batch, atoms, state, aliases):
        trajectories = {t.id: t for t in batch}
        current_batch = state.batch + 1
        fresh_trajs_by_claim: dict[str, list[str]] = {}
        for cid, claim in state.claims.items():
            tids = sorted({
                tid
                for p in claim.provenance
                if p.get("batch") == current_batch
                for tid in p.get("source_trajectories", [])
            })
            if tids:
                fresh_trajs_by_claim[cid] = tids

        contradict_relations = [
            {
                "source": r["source"],
                "target": r["target"],
                "relation": r["relation"],
                "batch": r.get("batch"),
                "overlap_scope": (r.get("judgment") or {}).get("overlap_scope", ""),
            }
            for r in state.relations
            if r.get("relation") == Relation.CONTRADICT.value
        ]

        output: list[EvidenceVote] = []
        claims = [c.public_record() for c in state.claims.values()]
        for i in range(0, len(claims), self.evidence_chunk_size):
            targets = claims[i:i+self.evidence_chunk_size]
            target_ids = {c["id"] for c in targets}

            active_contradictions: list[dict] = []
            seen_pairs: set[tuple[str, str]] = set()
            for r in contradict_relations:
                src, dst = r["source"], r["target"]
                for target_cid, basis_cid in ((src, dst), (dst, src)):
                    if target_cid not in target_ids:
                        continue
                    if basis_cid not in fresh_trajs_by_claim:
                        continue
                    if (target_cid, basis_cid) in seen_pairs:
                        continue
                    seen_pairs.add((target_cid, basis_cid))
                    active_contradictions.append(
                        {
                            "target_claim_id": target_cid,
                            "target_claim": state.claims[target_cid].claim,
                            "basis_id": basis_cid,
                            "basis_claim": state.claims[basis_cid].claim,
                            "basis_trajectories": fresh_trajs_by_claim[basis_cid],
                            "overlap_scope": r["overlap_scope"],
                        }
                    )

            extra_hint = (
                "\nEmit votes ONLY for target_claims. Other claims are relation context."
            )
            if active_contradictions:
                extra_hint += (
                    "\nInspect active_contradictions first: for each entry where the "
                    "current-batch feedback grounds basis_id against target_claim_id, "
                    "emit an opposition vote (sign=-1, claim_id=target_claim_id, "
                    "basis_id=basis_id) citing a feedback span from basis_trajectories."
                )

            result = self.client.complete("evidence", prompts.COMMON + prompts.EVIDENCE + extra_hint,
                {"trajectories": [to_data(t) for t in batch],
                 "atoms": [to_data(a) for a in atoms], "atom_to_canonical": aliases,
                 "target_claims": targets, "all_claims": claims,
                 "entailment_edges": sorted(state.edges),
                 "relations": contradict_relations,
                 "active_contradictions": active_contradictions})
            for raw in result.get("votes", []):
                try:
                    vote = EvidenceVote.from_dict(raw)
                except Exception:
                    continue
                resolved_cid = aliases.get(vote.claim_id, vote.claim_id)
                if resolved_cid not in target_ids:
                    continue
                if resolved_cid != vote.claim_id:
                    vote = replace(vote, claim_id=resolved_cid)
                if type(vote.sign) is not int or vote.sign not in (-1, 1) or not vote.rationale.strip():
                    continue
                fixed_span = _align_span(vote.span, trajectories)
                if fixed_span is None:
                    continue
                if vote.sign < 0:
                    basis = aliases.get(vote.basis_id, vote.basis_id)
                    if basis not in state.claims:
                        continue
                    has_contradict = any(
                        r["relation"] == Relation.CONTRADICT.value
                        and {r["source"], r["target"]} == {vote.claim_id, basis}
                        for r in state.relations
                    )
                    fresh_basis = any(
                        p["batch"] == current_batch and fixed_span.trajectory_id in p["source_trajectories"]
                        for p in state.claims[basis].provenance
                    )
                    if not (has_contradict and fresh_basis):
                        continue
                output.append(replace(vote, span=fixed_span))
        return output
