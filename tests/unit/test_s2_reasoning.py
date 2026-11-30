"""Regression tests for deterministic, conservative S2 primitives."""

from __future__ import annotations

from hashlib import sha256
import json

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.semantic_document import SemanticAssertion, SourceSpan
from hybrid_miner.mining.exact_matches import _Evidence, _expected_atom
from hybrid_miner.ontology import OntologyBundle
from hybrid_miner.reasoning.dispatch import _load_provenance, _parse_atom
from hybrid_miner.reasoning.primitives import (
    alias_normalize,
    cardinality_decrease,
    contradiction_check,
    fsm_transition,
    program_desugar,
    temporal_order,
)


BUNDLE = OntologyBundle.model_validate({
    "contract_version": "ontology-bundle-v1",
    "bundle_id": "test", "bundle_version": "1",
    "ontology_versions": ["v1"],
    "types": ["Researcher", "Institution", "Study", "Finding", "Proposition", "Measure", "State", "AstNode"],
    "predicates": [
        {"name": "AffiliatedWith", "ontology_version": "v1", "argument_types": [["Researcher"], ["Institution"]], "aliases": ["WorksAt"]},
        {"name": "Conducted", "ontology_version": "v1", "argument_types": [["Researcher"], ["Study"]]},
        {"name": "Reported", "ontology_version": "v1", "argument_types": [["Study"], ["Finding"]]},
        {"name": "Negated", "ontology_version": "v1", "argument_types": [["Proposition"]]},
        {"name": "StudyCount", "ontology_version": "v1", "argument_types": [["Measure"], ["Institution"]]},
        {"name": "Before", "ontology_version": "v1", "argument_types": [["Study"], ["Study"]]},
        {"name": "Decreased", "ontology_version": "v1", "argument_types": [["Measure"], ["Measure"]]},
        {"name": "CurrentState", "ontology_version": "v1", "argument_types": [["State"]]},
        {"name": "NextState", "ontology_version": "v1", "argument_types": [["State"], ["State"]]},
        {"name": "ForLoop", "ontology_version": "v1", "argument_types": [["AstNode"], ["AstNode"], ["AstNode"], ["AstNode"], ["AstNode"]]},
        {"name": "CoreWhileLoop", "ontology_version": "v1", "argument_types": [["AstNode"], ["AstNode"], ["AstNode"], ["AstNode"], ["AstNode"]]},
    ],
})


def assertion(
    predicate: str, arguments: tuple[str, ...], types: tuple[str, ...], start: int = 0
) -> SemanticAssertion:
    return SemanticAssertion(
        predicate=predicate,
        arguments=arguments,
        argument_types=types,
        status="extracted-hypothesis",
        confidence=1.0,
        source_spans=(SourceSpan(start=start, end=start + 1),),
    )


def test_aliases_validate_and_normalize_deterministically() -> None:
    source = assertion("WorksAt", ("eve", "mit"), ("Researcher", "Institution"))
    assert BUNDLE.validate_assertion(source).ok
    assert BUNDLE.canonical_predicate(source.predicate) == "AffiliatedWith"
    assert BUNDLE.predicate_version(source.predicate) == "v1"
    first = alias_normalize(source, BUNDLE, ops_budget=2)
    second = alias_normalize(source, BUNDLE, ops_budget=2)
    assert first is not None and second is not None
    assert first.to_canonical_json() == second.to_canonical_json()


def test_alias_evidence_uses_the_canonical_predicate_version() -> None:
    source = assertion("WorksAt", ("eve", "mit"), ("Researcher", "Institution"))
    row = _Evidence(
        corpus_id="corpus",
        document_id="document",
        bundle_id="test",
        bundle_version="1",
        ontology_version="v1",
        assertion_index=0,
        evidence_id="evidence:corpus:document:0",
        atom="(WorksAt@v1 ent:corpus:document:eve ent:corpus:document:mit)",
        parser={
            "provider": "test",
            "model": "test",
            "parser_version": "test",
            "prompt_version": "test",
            "ontology_versions": ["v1"],
        },
        assertion=source,
    )
    assert _expected_atom(row, {"AffiliatedWith": "v1"}, BUNDLE) == row.atom


def test_union_typed_atoms_are_loaded_only_with_provenance(tmp_path) -> None:
    bundle = OntologyBundle.model_validate(
        {
            **BUNDLE.model_dump(mode="json"),
            "predicates": [
                *BUNDLE.model_dump(mode="json")["predicates"],
                {
                    "name": "Flexible",
                    "ontology_version": "v1",
                    "argument_types": [["Researcher", "Study"], ["Finding"]],
                },
            ],
        }
    )
    atom = "(Flexible@v1 subject finding)"
    assert _parse_atom(atom, bundle) is None
    provenance = tmp_path / "provenance.jsonl"
    provenance.write_text(
        json.dumps(
            {
                "atom": atom,
                "evidence_id": "evidence:test:doc:0",
                "assertion": {
                    "argument_types": ["Researcher", "Finding"],
                    "source_spans": [{"start": 0, "end": 1}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assertions, evidence = _load_provenance(provenance, bundle)
    assert assertions[0].argument_types == ("Researcher", "Finding")
    assert evidence


def test_derivation_trace_has_only_explanation_fields() -> None:
    record = DerivationRecord.create(
        premises=("atom:a",), rule="AliasNormalize", operator_version="v2",
        result_atom="(P@v1 x)", source_evidence_ids=("ev:2", "ev:1"), ops=2,
    )
    payload = record.model_dump()
    assert payload["source_evidence_ids"] == ("ev:1", "ev:2")
    assert set(payload) == {
        "contract_version", "derivation_id", "premises", "rule",
        "operator_version", "result_atom", "source_evidence_ids", "ops",
    }


def test_duplicates_are_not_contradictions_but_explicit_negation_is() -> None:
    positive = assertion("Conducted", ("eve", "study"), ("Researcher", "Study"))
    assert contradiction_check((positive, positive), BUNDLE, ops_budget=10) is None
    prop = "prop:" + sha256(b"Conducted:eve:study").hexdigest()[:16]
    negative = assertion("Negated", (prop,), ("Proposition",), start=2)
    result = contradiction_check((positive, negative), BUNDLE, ops_budget=10)
    assert result is not None
    assert len(result.premises) == 2
    assert result.rule == "ContradictionCheck"


def test_temporal_state_count_and_rewrite_rules_are_conservative() -> None:
    earlier = assertion("Reported", ("study-a", "finding-a"), ("Study", "Finding"), 0)
    later = assertion("Reported", ("study-b", "finding-b"), ("Study", "Finding"), 4)
    before = temporal_order((later, earlier), BUNDLE, ops_budget=2)
    assert before is not None and "study-a study-b" in before.result_atom

    # Numeric identifiers, rather than alphabetical names, are required.
    old = assertion("StudyCount", ("count-10", "mit"), ("Measure", "Institution"), 0)
    new = assertion("StudyCount", ("count-8", "mit"), ("Measure", "Institution"), 4)
    decreased = cardinality_decrease((old, new), BUNDLE, ops_budget=2)
    assert decreased is not None and "count-10 count-8" in decreased.result_atom
    nonnumeric = assertion("StudyCount", ("count-b", "mit"), ("Measure", "Institution"))
    assert cardinality_decrease((nonnumeric, new), BUNDLE, ops_budget=2) is None

    current = assertion("CurrentState", ("submitted",), ("State",))
    transition = fsm_transition(
        (current,), {"submitted": "accepted"}, BUNDLE, ops_budget=2
    )
    assert transition is not None and "submitted accepted" in transition.result_atom

    for_loop = assertion(
        "ForLoop", ("loop", "init", "condition", "step", "body"),
        ("AstNode", "AstNode", "AstNode", "AstNode", "AstNode"),
    )
    rewrite = program_desugar((for_loop,), BUNDLE, ops_budget=3)
    assert rewrite is not None and rewrite.result_atom.startswith("(CoreWhileLoop@")
    assert program_desugar((for_loop,), BUNDLE, ops_budget=2) is None
