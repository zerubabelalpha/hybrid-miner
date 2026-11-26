"""Encode validated assertions and declarative source rules as PeTTa data.

The graph file contains only matchable relation atoms. A separate PeTTa
metadata space and a JSONL sidecar retain extraction evidence and provenance.
This is an interchange encoder, not PeTTa's graph canonicalizer or miner.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_miner.contracts.semantic_document import (
    ParserProvenance,
    SemanticAssertion,
    SemanticDocument,
)
from hybrid_miner.emission import symbols
from hybrid_miner.emission.semantic_rules import document_rule_graph
from hybrid_miner.normalization import normalize_assertion
from hybrid_miner.ontology import OntologyBundle


@dataclass(frozen=True, slots=True)
class EmissionResult:
    """Artifacts, ordinary assertion count and declarative source-rule count."""

    assertions: int
    facts: int
    atoms_path: Path
    metadata_path: Path
    provenance_path: Path
    rules: int = 0
    status_path: Path | None = None
    normalized_path: Path | None = None


def _entity_symbol(document: SemanticDocument, entity_id: str) -> str:
    return symbols.entity_symbol(document.corpus_id, document.document_id, entity_id)


def _evidence_symbol(document: SemanticDocument, index: int) -> str:
    return symbols.evidence_symbol(document.corpus_id, document.document_id, index)


def _fact(
    document: SemanticDocument,
    assertion_index: int,
    versions: dict[str, str],
    bundle: OntologyBundle,
) -> tuple[str, dict[str, object]]:
    assertion = document.assertions[assertion_index]
    if assertion.predicate == "ProvisionalRelation":
        version = f"{bundle.bundle_id}@{bundle.bundle_version}"
        assert assertion.provisional_relation_id is not None
        relation = f"rel:{symbols.component(assertion.provisional_relation_id)}"
        operands = [relation]
    else:
        # Alias predicates use their canonical predicate's ontology version,
        # but keep their source head.  S2 can therefore derive and explain the
        # canonical atom instead of silently rewriting the extraction.
        canonical = bundle.alias_map().get(assertion.predicate, assertion.predicate)
        version = versions[canonical]
        operands = []
    head = symbols.predicate_symbol(assertion.predicate, version)
    operands.extend(
        _entity_symbol(document, entity_id) for entity_id in assertion.arguments
    )
    fact = f"({head} {' '.join(operands)})"
    evidence: dict[str, object] = {
        "atom": fact,
        "assertion_index": assertion_index,
        "evidence_id": _evidence_symbol(document, assertion_index),
        "bundle_id": bundle.bundle_id,
        "bundle_version": bundle.bundle_version,
        "corpus_id": document.corpus_id,
        "document_id": document.document_id,
        "ontology_version": version,
        "parser": document.parser.model_dump(mode="json"),
        "assertion": assertion.model_dump(mode="json"),
    }
    return fact, evidence


def _normalized_fact(
    document: SemanticDocument,
    assertion: SemanticAssertion,
    bundle: OntologyBundle,
) -> str:
    """Build the alias-resolved, version-qualified atom for one assertion."""

    normalized = normalize_assertion(assertion, bundle)
    if assertion.predicate == "ProvisionalRelation":
        assert assertion.provisional_relation_id is not None
        relation = f"rel:{symbols.component(assertion.provisional_relation_id)}"
        operands = [relation]
    else:
        operands = []
    head = symbols.predicate_symbol(normalized.predicate, normalized.ontology_version)
    operands.extend(
        _entity_symbol(document, entity_id) for entity_id in assertion.arguments
    )
    return f"({head} {' '.join(operands)})"


def _assertion_metadata(
    document: SemanticDocument, index: int, fact: str, version: str
) -> list[str]:
    return assertion_metadata(
        assertion=document.assertions[index],
        parser=document.parser,
        corpus_id=document.corpus_id,
        document_id=document.document_id,
        index=index,
        fact=fact,
        version=version,
    )


def assertion_record(
    document: SemanticDocument, index: int, bundle: OntologyBundle
) -> tuple[str, dict[str, object]]:
    """The authoritative encoding reused to link artifacts to source records."""
    return _fact(
        document, index, {p.name: p.ontology_version for p in bundle.predicates}, bundle
    )


def assertion_metadata(
    *,
    assertion: SemanticAssertion,
    parser: ParserProvenance,
    corpus_id: str,
    document_id: str,
    index: int,
    fact: str,
    version: str,
) -> list[str]:
    """Shared emission/admission evidence; optional source fields stay optional."""
    evidence_id = symbols.evidence_symbol(corpus_id, document_id, index)
    lines = [
        f"(AssertionEvidence {evidence_id} {fact} {assertion.status} "
        f"{repr(assertion.confidence)})",
        f"(ParserProvenance {evidence_id} {symbols.component(parser.model)} "
        f"{symbols.component(parser.parser_version)} "
        f"{symbols.component(parser.prompt_version)})",
        f"(PredicateOntology {evidence_id} {symbols.component(version)})",
    ]
    lines.extend(
        f"(ParserOntology {evidence_id} {symbols.component(ontology_version)})"
        for ontology_version in parser.ontology_versions
    )
    lines.extend(
        f"(SourceSpan {evidence_id} {span.start} {span.end})"
        for span in assertion.source_spans
    )
    lines.extend(
        f"(Alternative {evidence_id} {symbols.component(alternative)})"
        for alternative in assertion.alternatives
    )
    if assertion.factuality is not None:
        lines.append(f"(Factuality {evidence_id} {assertion.factuality})")
    if assertion.conditional_on is not None:
        condition = symbols.entity_symbol(
            corpus_id, document_id, assertion.conditional_on
        )
        lines.append(f"(ConditionalOn {evidence_id} {condition})")
    return lines


def _write_atom_status(
    metadata_writer: Any,
    status_writer: Any,
    atom: str,
    evidence: dict[str, object],
) -> None:
    """Emit one ``(AtomStatus … extracted-hypothesis)`` metadata line.

    When *status_writer* is open, also write a ``facts.status.jsonl`` row keyed
    by the stable ``atom:`` ID so the Python side can join status without
    re-parsing the metadata space.
    """

    fact_id = symbols.atom_id(atom)
    metadata_writer.write(f"(AtomStatus {fact_id} extracted-hypothesis)\n")
    if status_writer is not None:
        record: dict[str, object] = {
            "fact_id": fact_id,
            "atom": atom,
            "status": "extracted-hypothesis",
        }
        if evidence.get("kind") == "rule":
            record["rule_index"] = evidence["rule_index"]
            record["fact_index"] = evidence["fact_index"]
        else:
            record["source_assertion_index"] = evidence["assertion_index"]
        status_writer.write(
            json.dumps(
                record,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        )


def emit_petta(
    *,
    bundle: OntologyBundle,
    input_path: str | Path,
    atoms_path: str | Path,
    metadata_path: str | Path,
    provenance_path: str | Path,
    status_path: str | Path | None = None,
    normalized_path: str | Path | None = None,
) -> EmissionResult:
    """Revalidate accepted JSONL and emit deterministic facts plus evidence.

    A source line with a bad contract, mismatched ontology, or repeated document
    ID aborts emission. Existing artifacts are never overwritten.

    When *status_path* is given, a ``facts.status.jsonl`` sidecar is written
    alongside the other artifacts, keyed by stable ``atom:`` IDs.  When
    *normalized_path* is given, a ``facts.normalized.metta`` sidecar is written
    with alias-resolved, version-qualified atoms.
    """

    source = Path(input_path)
    atoms = Path(atoms_path)
    metadata = Path(metadata_path)
    provenance = Path(provenance_path)
    status = Path(status_path) if status_path is not None else None
    normalized = Path(normalized_path) if normalized_path is not None else None
    all_paths: list[Path] = [source, atoms, metadata, provenance]
    if status is not None:
        all_paths.append(status)
    if normalized is not None:
        all_paths.append(normalized)
    if len({path.resolve() for path in all_paths}) != len(all_paths):
        raise ValueError("emission input and output paths must differ")
    if not source.is_file():
        raise FileNotFoundError(f"Validated document JSONL not found: {source}")
    for output in (atoms, metadata, provenance, status, normalized):
        if output is not None and output.exists():
            raise FileExistsError(f"Output already exists: {output}")

    versions = {item.name: item.ontology_version for item in bundle.predicates}
    atoms.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    provenance.parent.mkdir(parents=True, exist_ok=True)
    if status is not None:
        status.parent.mkdir(parents=True, exist_ok=True)
    if normalized is not None:
        normalized.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    rule_count = 0
    fact_count = 0
    seen: set[tuple[str, str]] = set()
    emitted_facts: set[str] = set()
    provisional_heads: set[tuple[str, str]] = set()
    rule_metadata_seen: set[str] = set()
    created: list[Path] = []
    try:
        with ExitStack() as files:
            reader = files.enter_context(source.open("r", encoding="utf-8"))
            atom_writer = files.enter_context(
                atoms.open("x", encoding="utf-8", newline="\n")
            )
            created.append(atoms)
            metadata_writer = files.enter_context(
                metadata.open("x", encoding="utf-8", newline="\n")
            )
            created.append(metadata)
            evidence_writer = files.enter_context(
                provenance.open("x", encoding="utf-8", newline="\n")
            )
            created.append(provenance)
            status_writer = (
                files.enter_context(status.open("x", encoding="utf-8", newline="\n"))
                if status is not None
                else None
            )
            if status is not None:
                created.append(status)
            normalized_writer = (
                files.enter_context(
                    normalized.open("x", encoding="utf-8", newline="\n")
                )
                if normalized is not None
                else None
            )
            if normalized is not None:
                created.append(normalized)
            for predicate in bundle.predicates:
                head = symbols.predicate_symbol(
                    predicate.name, predicate.ontology_version
                )
                metadata_writer.write(
                    f"(PredicateIdentity {head} {symbols.component(predicate.name)} "
                    f"{symbols.component(predicate.ontology_version)})\n"
                )
                for position, allowed in enumerate(predicate.argument_types):
                    for entity_type in allowed:
                        metadata_writer.write(
                            f"(AllowedType {head} {position} "
                            f"{symbols.component(entity_type)})\n"
                        )
            for line_number, line in enumerate(reader, start=1):
                try:
                    document = SemanticDocument.model_validate_json(line)
                    bundle.validate_document(document)
                    identity = (document.corpus_id, document.document_id)
                    if identity in seen:
                        raise ValueError(f"duplicate document {identity!r}")
                    seen.add(identity)
                except ValueError as error:
                    raise ValueError(f"line {line_number}: {error}") from error
                for entity in document.entities:
                    rule_metadata_seen.add(
                        f"(EntityType {_entity_symbol(document, entity.id)} "
                        f"{symbols.component(entity.type)})"
                    )
                    metadata_writer.write(
                        f"(EntityType {_entity_symbol(document, entity.id)} "
                        f"{symbols.component(entity.type)})\n"
                    )
                for index in range(len(document.assertions)):
                    fact, evidence = _fact(document, index, versions, bundle)
                    assertion = document.assertions[index]
                    if assertion.predicate == "ProvisionalRelation":
                        assert assertion.provisional_relation_id is not None
                        head = symbols.predicate_symbol(
                            "ProvisionalRelation", str(evidence["ontology_version"])
                        )
                        relation = symbols.component(assertion.provisional_relation_id)
                        identity = (head, relation)
                        if identity not in provisional_heads:
                            metadata_writer.write(
                                f"(ProvisionalPredicate {head} rel:{relation})\n"
                            )
                            provisional_heads.add(identity)
                    if fact not in emitted_facts:
                        atom_writer.write(fact + "\n")
                        emitted_facts.add(fact)
                        fact_count += 1
                        _write_atom_status(
                            metadata_writer, status_writer, fact, evidence
                        )
                        if normalized_writer is not None:
                            normalized_writer.write(
                                _normalized_fact(document, assertion, bundle) + "\n"
                            )
                    version = str(evidence["ontology_version"])
                    for metadata_atom in _assertion_metadata(
                        document, index, fact, version
                    ):
                        metadata_writer.write(metadata_atom + "\n")
                    evidence_writer.write(
                        json.dumps(
                            evidence,
                            allow_nan=False,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    count += 1
                for rule_index in range(len(document.rules)):
                    for part in document_rule_graph(document, bundle, rule_index):
                        if part.atom not in emitted_facts:
                            atom_writer.write(part.atom + "\n")
                            emitted_facts.add(part.atom)
                            fact_count += 1
                            _write_atom_status(
                                metadata_writer,
                                status_writer,
                                part.atom,
                                part.evidence,
                            )
                            if normalized_writer is not None:
                                normalized_writer.write(part.atom + "\n")
                        for metadata_atom in part.metadata:
                            if metadata_atom not in rule_metadata_seen:
                                metadata_writer.write(metadata_atom + "\n")
                                rule_metadata_seen.add(metadata_atom)
                        evidence_writer.write(
                            json.dumps(
                                part.evidence,
                                allow_nan=False,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                            + "\n"
                        )
                    rule_count += 1
    except BaseException:
        for output in created:
            output.unlink(missing_ok=True)
        raise
    return EmissionResult(
        count, fact_count, atoms, metadata, provenance, rule_count, status, normalized
    )
