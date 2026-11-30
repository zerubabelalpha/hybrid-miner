"""Deterministic dispatcher for bounded S2 operators."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.semantic_document import SemanticAssertion, SourceSpan
from hybrid_miner.emission.symbols import atom_id
from hybrid_miner.mining.canonicalize_patterns import parse_expression
from hybrid_miner.ontology import OntologyBundle
from hybrid_miner.reasoning.primitives import (
    alias_normalize,
    cardinality_decrease,
    contradiction_check,
    fsm_transition,
    program_desugar,
    temporal_order,
)

OPERATOR_ORDER = (
    "AliasNormalize",
    "ContradictionCheck",
    "TemporalOrder",
    "FSMTransition",
    "CardinalityDecrease",
    "ProgramDesugar",
)


def _parse_atom(
    atom: str,
    bundle: OntologyBundle,
    *,
    argument_types: tuple[str, ...] | None = None,
) -> SemanticAssertion | None:
    """Parse one graph atom into a typed assertion without losing aliases."""

    parsed = parse_expression(atom)
    if not isinstance(parsed, tuple) or len(parsed) < 2:
        return None
    head = parsed[0]
    if not isinstance(head, str) or "@" not in head:
        return None
    predicate = head.rsplit("@", 1)[0]
    arguments = tuple(value for value in parsed[1:] if isinstance(value, str))
    canonical = bundle.canonical_predicate(predicate)
    signature = bundle.signatures().get(canonical)
    if signature is None or len(arguments) != len(signature):
        return None
    if argument_types is None and any(len(allowed) != 1 for allowed in signature):
        # Graph atoms do not encode concrete argument types.  Provenance is
        # required for union-typed predicates rather than guessing one.
        return None
    if argument_types is not None:
        if len(argument_types) != len(signature) or any(
            actual not in allowed
            for actual, allowed in zip(argument_types, signature, strict=True)
        ):
            return None
    else:
        argument_types = tuple(next(iter(allowed)) for allowed in signature)
    return SemanticAssertion(
        predicate=predicate,
        arguments=arguments,
        argument_types=argument_types,
        status="extracted-hypothesis",
        confidence=1.0,
        source_spans=(SourceSpan(start=0, end=1),),
    )


def _load_provenance(
    path: Path, bundle: OntologyBundle
) -> tuple[list[SemanticAssertion], dict[str, tuple[str, ...]]]:
    """Load source spans and evidence IDs while retaining graph-level IDs."""

    assertions: list[SemanticAssertion] = []
    evidence_by_atom: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        payload = json.loads(line)
        if payload.get("kind") == "rule":
            continue
        atom = payload.get("atom")
        raw = payload.get("assertion")
        evidence_id = payload.get("evidence_id")
        if not isinstance(atom, str) or not isinstance(raw, dict):
            continue
        spans = raw.get("source_spans", [])
        try:
            argument_types = raw.get("argument_types")
            if not (
                isinstance(argument_types, list)
                and all(isinstance(value, str) for value in argument_types)
            ):
                continue
            parsed = _parse_atom(atom, bundle, argument_types=tuple(argument_types))
            if parsed is None:
                continue
            source_spans = tuple(SourceSpan.model_validate(span) for span in spans)
            if not source_spans:
                source_spans = parsed.source_spans
            parsed = SemanticAssertion.model_validate(
                {
                    **parsed.model_dump(),
                    "argument_types": argument_types,
                    "confidence": float(raw.get("confidence", 1.0)),
                    "factuality": raw.get("factuality"),
                    "notes": raw.get("notes"),
                    "source_spans": source_spans,
                }
            )
        except (TypeError, ValueError):
            continue
        assertions.append(parsed)
        if isinstance(evidence_id, str):
            evidence_by_atom.setdefault(atom_id(atom), []).append(evidence_id)
    return assertions, {
        key: tuple(sorted(set(value))) for key, value in evidence_by_atom.items()
    }


def _unique_assertions(
    assertions: Sequence[SemanticAssertion], bundle: OntologyBundle
) -> list[SemanticAssertion]:
    """Keep the first graph occurrence of each atom, preserving source order."""

    versions = {item.name: item.ontology_version for item in bundle.predicates}
    seen: set[str] = set()
    result: list[SemanticAssertion] = []
    for assertion in assertions:
        version = versions.get(bundle.canonical_predicate(assertion.predicate))
        if version is None:
            continue
        atom = f"({assertion.predicate}@{version} {' '.join(assertion.arguments)})"
        if atom not in seen:
            seen.add(atom)
            result.append(assertion)
    return result


def _with_evidence(
    record: DerivationRecord, evidence_by_atom: dict[str, tuple[str, ...]]
) -> DerivationRecord:
    links = tuple(
        sorted(
            {
                evidence_id
                for premise in record.premises
                for evidence_id in evidence_by_atom.get(premise, ())
            }
        )
    )
    return record.with_sources(links)


def run_operators(
    *,
    bundle: OntologyBundle,
    atoms_path: str | Path,
    derived_output_path: str | Path,
    derivations_output_path: str | Path,
    enabled: Sequence[str] = OPERATOR_ORDER,
    ops_budget: int = 1000,
    transition_table: dict[str, str] | None = None,
    provenance_path: str | Path | None = None,
) -> tuple[int, int]:
    """Run enabled operators in fixed order under one derivation-cost budget."""

    if ops_budget < 1:
        raise ValueError("ops_budget must be a positive integer")
    atoms_file = Path(atoms_path)
    derived_path = Path(derived_output_path)
    derivations_path = Path(derivations_output_path)
    if derived_path.exists() or derivations_path.exists():
        raise FileExistsError("dispatch output already exists")
    if not atoms_file.is_file():
        raise FileNotFoundError(f"fact graph not found: {atoms_file}")

    atoms = [line for line in atoms_file.read_text(encoding="utf-8").splitlines() if line]
    parsed_atoms = [assertion for atom in atoms if (assertion := _parse_atom(atom, bundle))]
    evidence_by_atom: dict[str, tuple[str, ...]] = {}
    assertions = parsed_atoms
    if provenance_path is not None and Path(provenance_path).is_file():
        prov_assertions, evidence_by_atom = _load_provenance(Path(provenance_path), bundle)
        known = {(item.predicate, item.arguments) for item in prov_assertions}
        assertions = prov_assertions + [
            item for item in parsed_atoms if (item.predicate, item.arguments) not in known
        ]
    assertions = _unique_assertions(assertions, bundle)
    if not assertions:
        assertions = parsed_atoms

    signatures = bundle.signatures()
    temporal_inputs = assertions if "Before" in signatures else []
    measure_inputs = assertions if "Decreased" in signatures else []
    state_inputs = [a for a in assertions if a.argument_types == ("State",)]

    records: list[DerivationRecord] = []
    spent = 0

    def add(record: DerivationRecord | None) -> bool:
        nonlocal spent
        if record is None:
            return False
        if spent + record.ops > ops_budget:
            return False
        records.append(_with_evidence(record, evidence_by_atom))
        spent += record.ops
        return True

    unknown = set(enabled) - set(OPERATOR_ORDER)
    if unknown:
        raise ValueError(f"unknown operators: {', '.join(sorted(unknown))}")
    for name in enabled:
        remaining = ops_budget - spent
        if remaining < 2:
            break
        if name == "AliasNormalize":
            for assertion in assertions:
                if not add(alias_normalize(assertion, bundle, ops_budget=ops_budget - spent)):
                    continue
                if ops_budget - spent < 2:
                    break
        elif name == "ContradictionCheck":
            add(contradiction_check(assertions, bundle, ops_budget=remaining))
        elif name == "TemporalOrder":
            add(temporal_order(temporal_inputs, bundle, ops_budget=remaining))
        elif name == "FSMTransition":
            add(fsm_transition(state_inputs, transition_table or {}, bundle, ops_budget=remaining))
        elif name == "CardinalityDecrease":
            add(cardinality_decrease(measure_inputs, bundle, ops_budget=remaining))
        elif name == "ProgramDesugar":
            add(program_desugar(assertions, bundle, ops_budget=remaining))

    # An existing fact never needs re-inserting in the combined graph. Keep
    # its derivation record, however, because it documents validation such as
    # an explicit contradiction.
    base_atoms = set(atoms)
    derived_atoms = sorted({record.result_atom for record in records if record.result_atom not in base_atoms})
    derived_path.parent.mkdir(parents=True, exist_ok=True)
    derivations_path.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        with derived_path.open("x", encoding="utf-8", newline="\n") as handle:
            created.append(derived_path)
            handle.writelines(atom + "\n" for atom in derived_atoms)
        with derivations_path.open("x", encoding="utf-8", newline="\n") as handle:
            created.append(derivations_path)
            handle.writelines(record.to_canonical_json() + "\n" for record in records)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return len(derived_atoms), len(records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hybrid_miner.reasoning.dispatch")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--atoms", type=Path, required=True)
    parser.add_argument("--derived-output", type=Path, required=True)
    parser.add_argument("--derivations-output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, help="facts.provenance.jsonl")
    parser.add_argument("--ops-budget", type=int, default=1000)
    parser.add_argument("--operators", nargs="+", default=list(OPERATOR_ORDER))
    parser.add_argument("--transition-table", nargs="*", metavar="FROM:TO", default=[])
    options = parser.parse_args(argv)
    transition_table: dict[str, str] = {}
    for pair in options.transition_table:
        if ":" not in pair:
            print(f"error: invalid transition {pair!r}; expected FROM:TO", file=sys.stderr)
            return 1
        before, after = pair.split(":", 1)
        transition_table[before] = after
    try:
        derived, derivations = run_operators(
            bundle=OntologyBundle.load_json(options.bundle),
            atoms_path=options.atoms,
            derived_output_path=options.derived_output,
            derivations_output_path=options.derivations_output,
            enabled=options.operators,
            ops_budget=options.ops_budget,
            transition_table=transition_table,
            provenance_path=options.provenance,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Derived atoms: {derived}")
    print(f"Derivation records: {derivations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
