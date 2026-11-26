"""Canonicalize assertion predicates for S2 reasoning operators.

``normalize_assertion`` resolves predicate aliases to their canonical form and
qualifies predicate IDs with ontology version.  The result carries a back-link
to the original :class:`SemanticAssertion` so provenance is never lost.

This is the canonical basis for four of the six S2 bounded operators
(alias-normalize, contradiction-check, temporal-order, cardinality-decrease).
In S1 the function is unused; in S2 the emission pipeline optionally writes a
``facts.normalized.metta`` sidecar produced from it.
"""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_miner.contracts.semantic_document import SemanticAssertion
from hybrid_miner.ontology import OntologyBundle


@dataclass(frozen=True, slots=True)
class NormalizedAssertion:
    """One assertion with its predicate resolved to canonical form."""

    predicate: str
    ontology_version: str
    assertion: SemanticAssertion

    @property
    def canonical_assertion(self) -> SemanticAssertion:
        """The original assertion with only its predicate canonicalized."""

        return self.assertion.model_copy(update={"predicate": self.predicate})


def normalize_assertion(
    assertion: SemanticAssertion, bundle: OntologyBundle
) -> NormalizedAssertion:
    """Resolve aliases and qualify predicate IDs with ontology version.

    Returns a :class:`NormalizedAssertion` with the same provenance back-link.
    For ``ProvisionalRelation`` the predicate and version are unchanged.
    """

    if assertion.predicate == "ProvisionalRelation":
        return NormalizedAssertion(
            predicate=assertion.predicate,
            ontology_version=f"{bundle.bundle_id}@{bundle.bundle_version}",
            assertion=assertion,
        )
    aliases = bundle.alias_map()
    canonical = aliases.get(assertion.predicate, assertion.predicate)
    versions = {p.name: p.ontology_version for p in bundle.predicates}
    if canonical not in versions:
        raise ValueError(f"cannot normalize unknown predicate {assertion.predicate!r}")
    return NormalizedAssertion(
        predicate=canonical,
        ontology_version=versions[canonical],
        assertion=assertion,
    )
