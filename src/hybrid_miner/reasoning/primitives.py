"""Small deterministic S2 reasoning primitives.

These operators intentionally do not guess. Each one has explicit input
conditions, produces at most one consequence, validates its output against
the ontology, and accounts for a bounded number of symbolic operations.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from hashlib import sha256

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.semantic_document import SemanticAssertion, SourceSpan
from hybrid_miner.emission.symbols import atom_id, component, predicate_symbol
from hybrid_miner.normalization import normalize_assertion
from hybrid_miner.ontology import OntologyBundle

OPERATOR_VERSION = "v2"
_NUMBER = re.compile(r"(?:^|[-_:])(\d+)(?:$|[-_:])")


def _version_for(predicate: str, bundle: OntologyBundle) -> str:
    canonical = bundle.alias_map().get(predicate, predicate)
    versions = {p.name: p.ontology_version for p in bundle.predicates}
    return versions[canonical]


def _atom_string(assertion: SemanticAssertion, bundle: OntologyBundle) -> str:
    """Render an assertion as the stable atom used by its source evidence."""

    if assertion.predicate == "ProvisionalRelation":
        assert assertion.provisional_relation_id is not None
        version = f"{bundle.bundle_id}@{bundle.bundle_version}"
        operands = [f"rel:{component(assertion.provisional_relation_id)}"]
    else:
        version = _version_for(assertion.predicate, bundle)
        operands = []
    operands.extend(assertion.arguments)
    return f"({predicate_symbol(assertion.predicate, version)} {' '.join(operands)})"


def _derived_assertion(
    predicate: str, arguments: tuple[str, ...], argument_types: tuple[str, ...]
) -> SemanticAssertion:
    return SemanticAssertion(
        predicate=predicate,
        arguments=arguments,
        argument_types=argument_types,
        status="extracted-hypothesis",
        confidence=1.0,
        source_spans=(SourceSpan(start=0, end=1),),
    )


def _make_derivation(
    *,
    rule: str,
    premises: tuple[str, ...],
    result_atom: str,
    result_assertion: SemanticAssertion,
    bundle: OntologyBundle,
    ops: int,
) -> DerivationRecord | None:
    if not bundle.validate_assertion(result_assertion).ok:
        return None
    return DerivationRecord.create(
        premises=premises,
        rule_or_computation=rule,  # type: ignore[arg-type]
        operator_version=OPERATOR_VERSION,
        result_atom_id=atom_id(result_atom),
        result_atom=result_atom,
        resource_cost={"ops": ops},
    )


def _prop_id(predicate: str, arguments: tuple[str, ...]) -> str:
    """Stable proposition identity for an explicitly negated ground fact."""

    # Emission qualifies document-local entities (``ent:...:alice``), while
    # semantic documents name them as ``alice``. Hash the local component so
    # an extracted ``Negated(prop:...)`` can refer to the same proposition.
    logical_arguments = tuple(
        argument.rsplit(":", 1)[-1] if argument.startswith("ent:") else argument
        for argument in arguments
    )
    payload = f"{predicate}:{':'.join(logical_arguments)}"
    return "prop:" + sha256(payload.encode("utf-8")).hexdigest()[:16]


def _canonical_key(
    assertion: SemanticAssertion, bundle: OntologyBundle
) -> tuple[str, tuple[str, ...]]:
    normalized = normalize_assertion(assertion, bundle)
    return normalized.predicate, assertion.arguments


def _span_start(assertion: SemanticAssertion) -> int:
    return min(span.start for span in assertion.source_spans)


def _numeric_value(identifier: str) -> int | None:
    """Read an explicitly encoded count, never alphabetic identifier order."""

    if identifier.isdecimal():
        return int(identifier)
    match = _NUMBER.search(identifier)
    return int(match.group(1)) if match else None


def alias_normalize(
    assertion: SemanticAssertion, bundle: OntologyBundle, *, ops_budget: int
) -> DerivationRecord | None:
    """Derive the canonical predicate for one source alias."""

    if ops_budget < 2:
        return None
    normalized = normalize_assertion(assertion, bundle)
    if normalized.predicate == assertion.predicate:
        return None
    result = normalized.canonical_assertion
    result_atom = (
        f"({predicate_symbol(normalized.predicate, normalized.ontology_version)} "
        f"{' '.join(result.arguments)})"
    )
    return _make_derivation(
        rule="AliasNormalize",
        premises=(atom_id(_atom_string(assertion, bundle)),),
        result_atom=result_atom,
        result_assertion=result,
        bundle=bundle,
        ops=2,
    )


def contradiction_check(
    propositions: Sequence[SemanticAssertion], bundle: OntologyBundle, *, ops_budget: int
) -> DerivationRecord | None:
    """Recognize an explicit ``P`` / ``Negated(P)`` contradiction.

    Repeated assertions are evidence repetition, not a contradiction. The
    negative input must name the stable proposition ID of a positive ground
    assertion; the resulting record joins both source facts.
    """

    positives: dict[str, SemanticAssertion] = {}
    negatives: list[SemanticAssertion] = []
    ops = 0
    for assertion in propositions:
        ops += 1
        if ops > ops_budget:
            return None
        canonical, arguments = _canonical_key(assertion, bundle)
        if canonical == "Negated" and len(arguments) == 1:
            negatives.append(assertion)
        elif canonical != "ProvisionalRelation":
            positives[_prop_id(canonical, arguments)] = assertion
    for negative in negatives:
        ops += 1
        if ops > ops_budget:
            return None
        positive = positives.get(negative.arguments[0])
        if positive is None:
            continue
        result = negative.model_copy(update={"predicate": "Negated"})
        result_atom = (
            f"({predicate_symbol('Negated', _version_for('Negated', bundle))} "
            f"{negative.arguments[0]})"
        )
        return _make_derivation(
            rule="ContradictionCheck",
            premises=(
                atom_id(_atom_string(positive, bundle)),
                atom_id(_atom_string(negative, bundle)),
            ),
            result_atom=result_atom,
            result_assertion=result,
            bundle=bundle,
            ops=ops,
        )
    return None


def temporal_order(
    events: Sequence[SemanticAssertion], bundle: OntologyBundle, *, ops_budget: int
) -> DerivationRecord | None:
    """Derive ``Before`` from two source events in explicit text-span order."""

    if len(events) < 2 or ops_budget < 2 or "Before" not in bundle.signatures():
        return None
    ordered = sorted(
        events, key=lambda item: (_span_start(item), _atom_string(item, bundle))
    )
    first, second = ordered[0], ordered[1]
    if not first.arguments or not second.arguments or first.arguments[0] == second.arguments[0]:
        return None
    before_signature = bundle.signatures()["Before"]
    event_type = first.argument_types[0]
    if (
        len(before_signature) != 2
        or event_type not in before_signature[0]
        or event_type not in before_signature[1]
    ):
        return None
    result = _derived_assertion(
        "Before", (first.arguments[0], second.arguments[0]), (event_type, event_type)
    )
    result_atom = (
        f"({predicate_symbol('Before', _version_for('Before', bundle))} "
        f"{first.arguments[0]} {second.arguments[0]})"
    )
    return _make_derivation(
        rule="TemporalOrder",
        premises=(
            atom_id(_atom_string(first, bundle)),
            atom_id(_atom_string(second, bundle)),
        ),
        result_atom=result_atom,
        result_assertion=result,
        bundle=bundle,
        ops=2,
    )


def fsm_transition(
    state_atoms: Sequence[SemanticAssertion],
    transition_table: dict[str, str],
    bundle: OntologyBundle,
    *,
    ops_budget: int,
) -> DerivationRecord | None:
    """Apply one declared transition to a unary, typed current-state fact."""

    if ops_budget < 2 or "NextState" not in bundle.signatures():
        return None
    for current in state_atoms:
        # A NextState relation is already a transition, not evidence of the
        # current state. Re-deriving it was the old self-justifying bug.
        if len(current.arguments) != 1 or current.argument_types != ("State",):
            continue
        next_state = transition_table.get(current.arguments[0])
        if next_state is None:
            continue
        result = _derived_assertion(
            "NextState", (current.arguments[0], next_state), ("State", "State")
        )
        result_atom = (
            f"({predicate_symbol('NextState', _version_for('NextState', bundle))} "
            f"{current.arguments[0]} {next_state})"
        )
        return _make_derivation(
            rule="FSMTransition",
            premises=(atom_id(_atom_string(current, bundle)),),
            result_atom=result_atom,
            result_assertion=result,
            bundle=bundle,
            ops=2,
        )
    return None


def cardinality_decrease(
    measure_atoms: Sequence[SemanticAssertion], bundle: OntologyBundle, *, ops_budget: int
) -> DerivationRecord | None:
    """Derive ``Decreased`` only from two numeric measures in one scope."""

    if len(measure_atoms) < 2 or ops_budget < 2 or "Decreased" not in bundle.signatures():
        return None
    ordered = sorted(
        measure_atoms, key=lambda item: (_span_start(item), _atom_string(item, bundle))
    )
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if len(previous.arguments) < 2 or previous.arguments[1:] != current.arguments[1:]:
            continue
        old_value = _numeric_value(previous.arguments[0])
        new_value = _numeric_value(current.arguments[0])
        if old_value is None or new_value is None or new_value >= old_value:
            continue
        measure_type = previous.argument_types[0]
        result = _derived_assertion(
            "Decreased",
            (previous.arguments[0], current.arguments[0]),
            (measure_type, measure_type),
        )
        result_atom = (
            f"({predicate_symbol('Decreased', _version_for('Decreased', bundle))} "
            f"{previous.arguments[0]} {current.arguments[0]})"
        )
        return _make_derivation(
            rule="CardinalityDecrease",
            premises=(
                atom_id(_atom_string(previous, bundle)),
                atom_id(_atom_string(current, bundle)),
            ),
            result_atom=result_atom,
            result_assertion=result,
            bundle=bundle,
            ops=2,
        )
    return None


def program_desugar(
    ast_atoms: Sequence[SemanticAssertion], bundle: OntologyBundle, *, ops_budget: int
) -> DerivationRecord | None:
    """Perform one declared, type-checked ``SugarX -> X`` rewrite."""

    if ops_budget < 2:
        return None
    for atom in ast_atoms:
        if not atom.predicate.startswith("Sugar") or atom.predicate == "Sugar":
            continue
        target = atom.predicate.removeprefix("Sugar")
        result = atom.model_copy(update={"predicate": target})
        if not bundle.validate_assertion(result).ok:
            continue
        result_atom = (
            f"({predicate_symbol(target, _version_for(target, bundle))} "
            f"{' '.join(atom.arguments)})"
        )
        return _make_derivation(
            rule="ProgramDesugar",
            premises=(atom_id(_atom_string(atom, bundle)),),
            result_atom=result_atom,
            result_assertion=result,
            bundle=bundle,
            ops=2,
        )
