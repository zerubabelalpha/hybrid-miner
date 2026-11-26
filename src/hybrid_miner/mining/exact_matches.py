"""Recover exact PeTTa bindings and source evidence for mined support records.

This audit artifact is not a promoted PatternRecord. Raw matching support is
verified separately from support under the distinct-ground-facts policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.semantic_document import (
    ParserProvenance,
    SemanticAssertion,
    SemanticDocument,
    SemanticRule,
)
from hybrid_miner.emission.semantic_rules import (
    document_rule_graph,
    rule_part,
    rule_source,
)
from hybrid_miner.emission.symbols import (
    component,
    entity_symbol,
    evidence_symbol,
    predicate_symbol,
)
from hybrid_miner.ingestion.admission import (
    DocumentKey,
    document_key,
    document_records,
    excluded_documents,
)
from hybrid_miner.mining.canonicalize_patterns import (
    Expression,
    canonicalize_pattern,
    parse_expression,
    render_expression,
)
from hybrid_miner.mining.pattern_predicates import pattern_predicates
from hybrid_miner.ontology import OntologyBundle

_MARKER = "CandidateBinding"
_MAX_BINDINGS = 10_000
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
_MAX_STDERR_BYTES = 1024 * 1024
_SUPPORT_POLICY = "distinct-ground-facts-v1"


class _ReusedGroundFact(ValueError):
    """A valid conjunction binding fails the distinct-ground-facts policy."""


class _ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Support(_ArtifactModel):
    pattern: str
    support: int = Field(strict=True, gt=0)
    graph_sha256: str
    petta_revision: str
    miner_revision: str


class _Evidence(_ArtifactModel):
    atom: str
    assertion_index: int = Field(strict=True, ge=0)
    evidence_id: str
    bundle_id: str
    bundle_version: str
    corpus_id: str
    document_id: str
    ontology_version: str
    parser: ParserProvenance
    assertion: SemanticAssertion


class _RuleEvidence(_ArtifactModel):
    kind: Literal["rule"]
    atom: str
    rule_index: int = Field(strict=True, ge=0)
    fact_index: int = Field(strict=True, ge=0)
    evidence_id: str
    bundle_id: str
    bundle_version: str
    corpus_id: str
    document_id: str
    ontology_version: str
    parser: ParserProvenance
    rule: SemanticRule
    entity_types: dict[str, str]


EvidenceEntry = _Evidence | _RuleEvidence


def _revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _json_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _facts(path: Path) -> set[str]:
    facts: set[str] = set()
    for number, line in enumerate(_json_lines(path), start=1):
        expression = parse_expression(line)
        if (
            not isinstance(expression, tuple)
            or len(expression) < 2
            or any(
                not isinstance(part, str) or part.startswith("$") for part in expression
            )
            or render_expression(expression) != line
            or line in facts
        ):
            raise ValueError(f"invalid or duplicate ground fact on line {number}")
        facts.add(line)
    if not facts:
        raise ValueError("fact graph is empty")
    return facts


def _documents(
    path: Path, bundle: OntologyBundle, excluded: set[DocumentKey] | None = None
) -> dict[tuple[str, str], SemanticDocument]:
    documents: dict[tuple[str, str], SemanticDocument] = {}
    for key, line in document_records(path).items():
        if excluded is not None and key in excluded:
            continue
        document = bundle.validate_document(SemanticDocument.model_validate_json(line))
        documents[key] = document
    return documents


def _expected_atom(
    row: _Evidence, versions: dict[str, str], bundle: OntologyBundle
) -> str:
    assertion = row.assertion
    if assertion.predicate == "ProvisionalRelation":
        version = f"{bundle.bundle_id}@{bundle.bundle_version}"
        assert assertion.provisional_relation_id is not None
        operands = [f"rel:{component(assertion.provisional_relation_id)}"]
    else:
        version = versions[assertion.predicate]
        operands = []
    if row.ontology_version != version:
        raise ValueError(f"wrong ontology version for {row.evidence_id}")
    operands.extend(
        entity_symbol(row.corpus_id, row.document_id, argument)
        for argument in assertion.arguments
    )
    return f"({predicate_symbol(assertion.predicate, version)} {' '.join(operands)})"


def _evidence_index(
    path: Path,
    facts: set[str],
    documents: dict[tuple[str, str], SemanticDocument],
    bundle: OntologyBundle,
    excluded: set[DocumentKey] | None = None,
    *,
    semantic_mode: Literal["S1", "S2", "S3"] = "S1",
) -> dict[str, tuple[EvidenceEntry, ...]]:
    versions = {item.name: item.ontology_version for item in bundle.predicates}
    indexed: dict[str, list[EvidenceEntry]] = defaultdict(list)
    seen: set[tuple[str, str, str, int, int]] = set()
    for number, line in enumerate(_json_lines(path), start=1):
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"provenance line {number} is not an object")
        if excluded is not None and document_key(payload) in excluded:
            continue
        if payload.get("kind") == "rule":
            rule_row = _RuleEvidence.model_validate_json(line)
            document = documents.get((rule_row.corpus_id, rule_row.document_id))
            key = (
                rule_row.corpus_id,
                rule_row.document_id,
                "rule",
                rule_row.rule_index,
                rule_row.fact_index,
            )
            if document is None or rule_row.rule_index >= len(document.rules):
                raise ValueError(f"rule provenance line {number} has no source rule")
            parts = document_rule_graph(document, bundle, rule_row.rule_index)
            if (
                rule_row.fact_index >= len(parts)
                or rule_row.model_dump(mode="json")
                != parts[rule_row.fact_index].evidence
                or rule_row.atom not in facts
                or key in seen
            ):
                raise ValueError(
                    f"rule provenance line {number} disagrees with validated inputs"
                )
            indexed[rule_row.atom].append(rule_row)
            seen.add(key)
            continue
        row = _Evidence.model_validate_json(line)
        identity = (row.corpus_id, row.document_id)
        key = (*identity, "assertion", row.assertion_index, 0)
        document = documents.get(identity)
        if (
            row.bundle_id != bundle.bundle_id
            or row.bundle_version != bundle.bundle_version
            or document is None
            or row.assertion_index >= len(document.assertions)
            or row.parser != document.parser
            or row.assertion != document.assertions[row.assertion_index]
            or row.evidence_id
            != evidence_symbol(row.corpus_id, row.document_id, row.assertion_index)
            or row.atom != _expected_atom(row, versions, bundle)
            or row.atom not in facts
            or key in seen
        ):
            raise ValueError(
                f"provenance line {number} disagrees with validated inputs"
            )
        indexed[row.atom].append(row)
        seen.add(key)
    expected = {
        (doc.corpus_id, doc.document_id, "assertion", index, 0)
        for doc in documents.values()
        for index in range(len(doc.assertions))
    }
    expected.update(
        (doc.corpus_id, doc.document_id, "rule", index, part)
        for doc in documents.values()
        for index in range(len(doc.rules))
        for part in range(len(document_rule_graph(doc, bundle, index)))
    )
    if seen != expected:
        raise ValueError("facts, provenance, and document assertions do not agree")
    if semantic_mode == "S1":
        if set(indexed) != facts:
            raise ValueError("facts, provenance, and document assertions do not agree")
    else:
        if not set(indexed) <= facts:
            raise ValueError(
                "provenance references atoms absent from the fact graph"
            )
    return {atom: tuple(rows) for atom, rows in indexed.items()}


def _pattern_clauses(
    pattern: str, bundle: OntologyBundle
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    expression = parse_expression(pattern)
    if not isinstance(expression, tuple):
        raise ValueError("pattern must be an expression")
    raw_clauses: tuple[Expression, ...] = (
        expression[1:] if expression[0] == "," else (expression,)
    )
    allowed_heads = pattern_predicates(bundle)
    clauses: list[tuple[str, ...]] = []
    variables: list[str] = []
    for clause in raw_clauses:
        if (
            not isinstance(clause, tuple)
            or len(clause) < 2
            or any(not isinstance(item, str) for item in clause)
            or clause[0] not in allowed_heads
        ):
            raise ValueError("pattern has an unsupported or ungrounded predicate")
        flat = tuple(item for item in clause if isinstance(item, str))
        allowed_heads[flat[0]].validate_clause(flat, bundle)
        clauses.append(flat)
        for token in flat[1:]:
            if token.startswith("$") and token not in variables:
                variables.append(token)
    if not clauses or len(clauses) > 6:
        raise ValueError("unsupported pattern conjunction size")
    return tuple(clauses), tuple(variables)


def _collect_bindings(
    command: list[str],
    patterns: dict[int, tuple[str, tuple[str, ...]]],
    *,
    cwd: str,
    timeout_seconds: int,
    max_bindings: int,
    max_output_bytes: int,
) -> dict[int, list[tuple[str, ...]]]:
    """Consume bounded runtime output; never return a truncated binding set."""
    results: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    timed_out = threading.Event()
    stderr_exceeded = threading.Event()
    diagnostics = bytearray()
    with subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert process.stdout is not None and process.stderr is not None
        stderr_stream = process.stderr

        def stop() -> None:
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

        def expire() -> None:
            timed_out.set()
            stop()

        def drain_stderr() -> None:
            consumed = 0
            while chunk := os.read(stderr_stream.fileno(), 8192):
                consumed += len(chunk)
                diagnostics.extend(chunk)
                del diagnostics[:-2000]
                if consumed > _MAX_STDERR_BYTES:
                    stderr_exceeded.set()
                    stop()
                    break

        timer = threading.Timer(timeout_seconds, expire)
        reader = threading.Thread(target=drain_stderr, daemon=True)
        timer.start()
        reader.start()
        failure: BaseException | None = None
        try:
            consumed = 0
            while raw := process.stdout.readline(max_output_bytes - consumed + 1):
                consumed += len(raw)
                if consumed > max_output_bytes:
                    raise ValueError(
                        f"PeTTa exact query exceeds {max_output_bytes} output bytes"
                    )
                line = raw.decode("utf-8", errors="strict").strip()
                if not line.startswith(f"({_MARKER} "):
                    continue
                parsed = parse_expression(line)
                if (
                    not isinstance(parsed, tuple)
                    or len(parsed) < 2
                    or not isinstance(parsed[1], str)
                    or not parsed[1].isdigit()
                    or any(not isinstance(item, str) for item in parsed[2:])
                ):
                    raise ValueError(f"invalid PeTTa binding: {line}")
                index = int(parsed[1])
                if index not in patterns or len(parsed) != 2 + len(patterns[index][1]):
                    raise ValueError(f"unexpected PeTTa binding: {line}")
                if len(results[index]) >= max_bindings:
                    raise ValueError(
                        f"pattern {index} exceeds {max_bindings} exact bindings"
                    )
                results[index].append(
                    tuple(item for item in parsed[2:] if isinstance(item, str))
                )
            process.wait()
        except BaseException as error:
            failure = error
            stop()
            process.wait()
        finally:
            timer.cancel()
            timer.join()
            reader.join()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout_seconds)
    if stderr_exceeded.is_set():
        raise ValueError(f"PeTTa exact query exceeds {_MAX_STDERR_BYTES} stderr bytes")
    if failure is not None:
        raise failure
    if process.returncode:
        raise RuntimeError(
            f"PeTTa exact matching exited {process.returncode}: "
            f"{diagnostics.decode('utf-8', errors='replace').strip()}"
        )
    return results


def _query_bindings(
    patterns: dict[int, tuple[str, tuple[str, ...]]],
    *,
    atoms_path: Path,
    petta_root: Path,
    swipl: str,
    timeout_seconds: int,
    max_bindings: int = _MAX_BINDINGS,
    max_output_bytes: int = _MAX_OUTPUT_BYTES,
) -> dict[int, list[tuple[str, ...]]]:
    script_lines = [f"!(import! &db {atoms_path.resolve().as_posix()})"]
    for index, (pattern, variables) in patterns.items():
        body = " ".join((_MARKER, str(index), *variables))
        script_lines.append(f"!(match &db {pattern} ({body}))")
    with tempfile.TemporaryDirectory(prefix="hybrid-miner-bindings-") as temporary:
        script = Path(temporary) / "bindings.metta"
        script.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
        return _collect_bindings(
            [
                swipl,
                "--stack_limit=8g",
                "-q",
                "-s",
                str(petta_root.resolve() / "src" / "main.pl"),
                "--",
                str(script),
                "--silent",
            ],
            patterns,
            cwd=temporary,
            timeout_seconds=timeout_seconds,
            max_bindings=max_bindings,
            max_output_bytes=max_output_bytes,
        )


def _linked_binding(
    clauses: tuple[tuple[str, ...], ...],
    variables: tuple[str, ...],
    values: tuple[str, ...],
    *,
    facts: set[str],
    evidence: dict[str, tuple[EvidenceEntry, ...]],
    documents: dict[tuple[str, str], SemanticDocument],
    derivations: dict[str, DerivationRecord] | None = None,
) -> dict[str, object]:
    bindings = dict(zip(variables, values, strict=True))
    grounded = tuple(
        render_expression(tuple(bindings.get(part, part) for part in clause))
        for clause in clauses
    )
    if any(atom not in facts for atom in grounded):
        raise ValueError("PeTTa binding does not resolve to emitted facts")
    # Fact-reuse detection: for S2/S3, derived atoms resolve to their
    # linked extraction hypotheses so the same underlying evidence is
    # not double-counted across clauses.
    if derivations is not None:
        source_ids: list[str] = []
        for atom in grounded:
            derivation = derivations.get(atom)
            if derivation is not None:
                source_ids.extend(derivation.linked_extraction_hypothesis_ids)
            else:
                for entry in evidence.get(atom, ()):
                    source_ids.append(entry.evidence_id)
        if len(set(source_ids)) != len(source_ids):
            raise _ReusedGroundFact(
                "one binding reuses a ground fact across clauses"
            )
    elif len(set(grounded)) != len(grounded):
        raise _ReusedGroundFact("one binding reuses a ground fact across clauses")
    derivations_present = derivations is not None
    rows: list[EvidenceEntry] = []
    derivation_traces: list[dict[str, object]] = []
    for atom in grounded:
        if atom in evidence:
            rows.extend(evidence[atom])
            continue
        if derivations_present and derivations is not None:
            derivation = derivations.get(atom)
            if derivation is not None:
                derivation_traces.append(
                    {
                        "atom": atom,
                        "derivation_id": derivation.derivation_id,
                        "rule_or_computation": derivation.rule_or_computation,
                        "linked_extraction_hypothesis_ids": list(
                            derivation.linked_extraction_hypothesis_ids
                        ),
                    }
                )
                # Resolve to original extraction evidence via linked hypotheses
                for eid in derivation.linked_extraction_hypothesis_ids:
                    for ev_atom, ev_entries in evidence.items():
                        if any(e.evidence_id == eid for e in ev_entries):
                            rows.extend(ev_entries)
                            break
                continue
        raise ValueError(f"no evidence for grounded atom {atom!r}")
    identities = {(row.corpus_id, row.document_id) for row in rows}
    if len(identities) != 1:
        raise ValueError("one binding crosses source documents")
    if len(set(grounded)) != len(grounded):
        raise _ReusedGroundFact("one binding reuses a ground fact across clauses")
    linked = []
    for row in rows:
        document = documents[(row.corpus_id, row.document_id)]
        if isinstance(row, _RuleEvidence):
            name, _ = rule_part(row.rule, row.fact_index)
            spans, confidence = rule_source(row.rule, row.fact_index)
            linked.append(
                {
                    "kind": "rule",
                    "evidence_id": row.evidence_id,
                    "atom": row.atom,
                    "predicate": name,
                    "ontology_version": row.ontology_version,
                    "rule_id": row.rule.id,
                    "rule_index": row.rule_index,
                    "fact_index": row.fact_index,
                    "status": row.rule.status,
                    "factuality": "hypothetical",
                    "confidence": confidence,
                    "source_spans": [
                        {
                            "start": span.start,
                            "end": span.end,
                            "text": document.source_text[span.start : span.end],
                        }
                        for span in spans
                    ],
                }
            )
            continue
        linked.append(
            {
                "evidence_id": row.evidence_id,
                "atom": row.atom,
                "predicate": row.assertion.predicate,
                **(
                    {"provisional_relation_id": row.assertion.provisional_relation_id}
                    if row.assertion.predicate == "ProvisionalRelation"
                    else {}
                ),
                "ontology_version": row.ontology_version,
                "status": row.assertion.status,
                "factuality": row.assertion.factuality,
                "confidence": row.assertion.confidence,
                "source_spans": [
                    {
                        "start": span.start,
                        "end": span.end,
                        "text": document.source_text[span.start : span.end],
                    }
                    for span in row.assertion.source_spans
                ],
            }
        )
    corpus_id, document_id = next(iter(identities))
    result: dict[str, object] = {
        "variables": bindings,
        "facts": grounded,
        "corpus_id": corpus_id,
        "document_id": document_id,
        "evidence": linked,
    }
    if derivation_traces:
        result["derivation_trace"] = derivation_traces
    return result


def _binding_order(binding: dict[str, object]) -> tuple[str, str, str]:
    """Order source-verified bindings without changing occurrence contents."""
    return (
        str(binding["corpus_id"]),
        str(binding["document_id"]),
        json.dumps(binding["variables"], sort_keys=True, ensure_ascii=False),
    )


def recover_exact_matches(
    *,
    bundle: OntologyBundle,
    documents_path: Path,
    atoms_path: Path,
    provenance_path: Path,
    support_path: Path,
    petta_root: Path,
    miner_root: Path,
    output_path: Path,
    rejected_path: Path,
    admission_path: Path | None = None,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
    max_bindings: int = _MAX_BINDINGS,
    max_output_bytes: int = _MAX_OUTPUT_BYTES,
    min_support: int = 2,
    semantic_mode: Literal["S1", "S2", "S3"] = "S1",
    derivations_path: Path | None = None,
) -> tuple[int, int]:
    """Validate artifacts, query PeTTa, and write accepted/rejected bindings."""

    inputs: tuple[Path, ...] = (
        documents_path,
        atoms_path,
        provenance_path,
        support_path,
    )
    if admission_path is not None:
        inputs += (admission_path,)
    outputs = (output_path, rejected_path)
    if len({path.resolve() for path in (*inputs, *outputs)}) != len(inputs) + len(
        outputs
    ):
        raise ValueError("input and output paths must all differ")
    if any(path.exists() for path in outputs):
        raise FileExistsError("exact-match output already exists")
    for name, limit in (
        ("timeout_seconds", timeout_seconds),
        ("max_bindings", max_bindings),
        ("max_output_bytes", max_output_bytes),
    ):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 1
    ):
        raise ValueError("min_support must be a positive integer")
    facts = _facts(atoms_path)
    quarantined = excluded_documents(
        admission_path,
        bundle=bundle,
        documents_path=documents_path,
        provenance_path=provenance_path,
        atoms_path=atoms_path,
    )
    documents = _documents(documents_path, bundle, quarantined)
    evidence = _evidence_index(
        provenance_path,
        facts,
        documents,
        bundle,
        quarantined,
        semantic_mode=semantic_mode,
    )
    derivations: dict[str, DerivationRecord] | None = None
    if semantic_mode in ("S2", "S3") and derivations_path is not None:
        derivations = {}
        for line in _json_lines(derivations_path):
            deriv_record = DerivationRecord.from_canonical_json(line)
            derivations[deriv_record.result_atom] = deriv_record
    graph_sha256 = hashlib.sha256(atoms_path.read_bytes()).hexdigest()
    petta_revision = _revision(petta_root)
    miner_revision = _revision(miner_root)
    support = [_Support.model_validate_json(line) for line in _json_lines(support_path)]
    patterns: dict[int, tuple[str, tuple[str, ...]]] = {}
    clauses_by_index: dict[int, tuple[tuple[str, ...], ...]] = {}
    rejected: list[dict[str, object]] = []
    for index, record in enumerate(support):
        if (
            record.graph_sha256 != graph_sha256
            or record.petta_revision != petta_revision
            or record.miner_revision != miner_revision
        ):
            raise ValueError(
                f"support line {index + 1} has a different graph or runtime"
            )
        try:
            if canonicalize_pattern(record.pattern) != record.pattern:
                raise ValueError("pattern is not in canonical form")
            clauses, variables = _pattern_clauses(record.pattern, bundle)
        except ValueError as error:
            rejected.append(
                {
                    "pattern": record.pattern,
                    "reported_support": record.support,
                    "reason": str(error),
                }
            )
            continue
        patterns[index] = (record.pattern, variables)
        clauses_by_index[index] = clauses
    queried = (
        _query_bindings(
            patterns,
            atoms_path=atoms_path,
            petta_root=petta_root,
            swipl=swipl,
            timeout_seconds=timeout_seconds,
            max_bindings=max_bindings,
            max_output_bytes=max_output_bytes,
        )
        if patterns
        else {}
    )
    accepted: list[dict[str, object]] = []
    for index, (pattern, variables) in patterns.items():
        record = support[index]
        raw = sorted(queried.get(index, []))
        linked: list[dict[str, object]] = []
        excluded: list[dict[str, object]] = []
        try:
            if len(raw) != record.support or len(set(raw)) != len(raw):
                raise ValueError(
                    f"reported support {record.support} disagrees with "
                    f"{len(raw)} distinct exact PeTTa bindings"
                )
            for values in raw:
                try:
                    linked.append(
                        _linked_binding(
                            clauses_by_index[index],
                            variables,
                            values,
                            facts=facts,
                            evidence=evidence,
                            documents=documents,
                            derivations=derivations,
                        )
                    )
                except _ReusedGroundFact as error:
                    excluded.append(
                        {
                            "variables": dict(zip(variables, values, strict=True)),
                            "reason": str(error),
                        }
                    )
            if len(linked) < min_support:
                raise ValueError(
                    f"qualifying support {len(linked)} is below minimum {min_support}"
                    + (
                        "; a binding that reuses a ground fact is excluded"
                        if excluded
                        else ""
                    )
                )
        except ValueError as error:
            rejected.append(
                {
                    "pattern": pattern,
                    "reported_support": record.support,
                    "reason": str(error),
                    "qualifying_support": len(linked),
                    "excluded_bindings": excluded,
                    "support_policy": _SUPPORT_POLICY,
                    "minimum_support": min_support,
                }
            )
            continue
        linked.sort(key=_binding_order)
        accepted.append(
            {
                "pattern": pattern,
                "reported_support": record.support,
                "qualifying_support": len(linked),
                "excluded_bindings": excluded,
                "support_policy": _SUPPORT_POLICY,
                "minimum_support": min_support,
                "exact_bindings": linked,
                "graph_sha256": graph_sha256,
                "petta_revision": petta_revision,
                "miner_revision": miner_revision,
                "bundle_id": bundle.bundle_id,
                "bundle_version": bundle.bundle_version,
                "semantic_mode": semantic_mode,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        with ExitStack() as stack:
            accepted_file = stack.enter_context(output_path.open("x", encoding="utf-8"))
            created.append(output_path)
            rejected_file = stack.enter_context(
                rejected_path.open("x", encoding="utf-8")
            )
            created.append(rejected_path)
            for item in accepted:
                accepted_file.write(
                    json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n"
                )
            for item in rejected:
                rejected_file.write(
                    json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n"
                )
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return len(accepted), len(rejected)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argparse.ArgumentParser(
        prog="python -m hybrid_miner.mining.exact_matches"
    )
    for name in (
        "bundle",
        "documents",
        "atoms",
        "provenance",
        "support",
        "petta-root",
        "miner-root",
        "output",
        "rejected-output",
    ):
        arguments.add_argument(f"--{name}", type=Path, required=True)
    arguments.add_argument("--swipl", default="swipl")
    arguments.add_argument("--admission", type=Path)
    arguments.add_argument("--timeout-seconds", type=int, default=120)
    arguments.add_argument("--max-bindings", type=int, default=_MAX_BINDINGS)
    arguments.add_argument("--max-output-bytes", type=int, default=_MAX_OUTPUT_BYTES)
    arguments.add_argument(
        "--min-support",
        type=int,
        default=2,
        help="minimum distinct-fact bindings after filtering (default: 2)",
    )
    arguments.add_argument(
        "--semantic-mode",
        choices=["S1", "S2", "S3"],
        default="S1",
    )
    arguments.add_argument("--derivations", type=Path)
    options = arguments.parse_args(argv)
    try:
        accepted, rejected = recover_exact_matches(
            bundle=OntologyBundle.load_json(options.bundle),
            documents_path=options.documents,
            atoms_path=options.atoms,
            provenance_path=options.provenance,
            support_path=options.support,
            petta_root=options.petta_root,
            miner_root=options.miner_root,
            output_path=options.output,
            rejected_path=options.rejected_output,
            admission_path=options.admission,
            swipl=options.swipl,
            min_support=options.min_support,
            timeout_seconds=options.timeout_seconds,
            max_bindings=options.max_bindings,
            max_output_bytes=options.max_output_bytes,
            semantic_mode=options.semantic_mode,
            derivations_path=options.derivations,
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Evidence-backed patterns: {accepted} -> {options.output}")
    print(f"Rejected patterns: {rejected} -> {options.rejected_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
