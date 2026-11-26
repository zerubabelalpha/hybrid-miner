"""Validated, repository-neutral ontology bundle input.

The bundle records signatures, not ontology rules or production catalog data.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hybrid_miner.contracts.semantic_document import (
    SemanticAssertion,
    SemanticDocument,
)

ONTOLOGY_BUNDLE_CONTRACT_VERSION: Literal["ontology-bundle-v1"] = "ontology-bundle-v1"
_IDENTIFIER_RE = re.compile(r"^[^\s]+$")


def _identifier(value: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError("identifier must be nonempty and contain no whitespace")
    return value


def _unique_identifiers(values: tuple[str, ...]) -> tuple[str, ...]:
    for value in values:
        _identifier(value)
    if len(set(values)) != len(values):
        raise ValueError("identifiers must be unique")
    return values


@dataclass(frozen=True, slots=True)
class ValidationResult:
    ok: bool
    errors: tuple[str, ...] = ()


class _BundleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PredicateSignature(_BundleModel):
    """Allowed entity types at each position of a named predicate."""

    name: str
    ontology_version: str
    argument_types: tuple[tuple[str, ...], ...] = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    canonical_of: str | None = None

    @field_validator("name", "ontology_version")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        return _identifier(value)

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for alias in value:
            _identifier(alias)
        if len(set(value)) != len(value):
            raise ValueError("aliases must be unique")
        return value

    @field_validator("canonical_of")
    @classmethod
    def validate_canonical_of(cls, value: str | None) -> str | None:
        return _identifier(value) if value is not None else None

    @field_validator("argument_types")
    @classmethod
    def validate_argument_types(
        cls, value: tuple[tuple[str, ...], ...]
    ) -> tuple[tuple[str, ...], ...]:
        for allowed in value:
            if not allowed:
                raise ValueError("each argument position needs an allowed type")
            _unique_identifiers(allowed)
        return value


class OntologyBundle(_BundleModel):
    """One explicit bundle release and the predicate signatures it permits."""

    contract_version: Literal["ontology-bundle-v1"]
    bundle_id: str
    bundle_version: str
    ontology_versions: tuple[str, ...] = Field(min_length=1)
    types: tuple[str, ...] = Field(min_length=1)
    predicates: tuple[PredicateSignature, ...] = ()

    @field_validator("bundle_id", "bundle_version")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        return _identifier(value)

    @field_validator("ontology_versions", "types")
    @classmethod
    def validate_identifier_list(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _unique_identifiers(value)

    @model_validator(mode="after")
    def validate_catalog(self) -> OntologyBundle:
        known_types = set(self.types)
        known_versions = set(self.ontology_versions)
        names: set[str] = set()
        all_aliases: set[str] = set()
        for predicate in self.predicates:
            if predicate.name == "ProvisionalRelation":
                raise ValueError(
                    "ProvisionalRelation is reserved for uncataloged hypotheses"
                )
            if predicate.name in names:
                raise ValueError(f"duplicate predicate {predicate.name!r}")
            names.add(predicate.name)
            if predicate.name in all_aliases:
                raise ValueError(
                    f"predicate {predicate.name!r} collides with an existing alias"
                )
            for alias in predicate.aliases:
                if alias in names or alias in all_aliases:
                    raise ValueError(f"duplicate alias {alias!r}")
                all_aliases.add(alias)
            if predicate.canonical_of is not None:
                if predicate.canonical_of not in names and (
                    predicate.canonical_of not in all_aliases
                ):
                    raise ValueError(
                        f"predicate {predicate.name!r} canonical_of "
                        f"{predicate.canonical_of!r} is not a known predicate"
                    )
                if predicate.aliases:
                    raise ValueError(
                        f"predicate {predicate.name!r} cannot declare both "
                        "aliases and canonical_of"
                    )
            if predicate.ontology_version not in known_versions:
                raise ValueError(
                    f"predicate {predicate.name!r} has undeclared ontology version"
                )
            for allowed in predicate.argument_types:
                unknown = set(allowed) - known_types
                if unknown:
                    raise ValueError(
                        f"predicate {predicate.name!r} uses undeclared types: "
                        f"{sorted(unknown)}"
                    )
        return self

    def signatures(self) -> dict[str, tuple[frozenset[str], ...]]:
        """Compile the shape expected by SemanticDocument signature checks."""

        return {
            predicate.name: tuple(
                frozenset(allowed) for allowed in predicate.argument_types
            )
            for predicate in self.predicates
        }

    def validate_document(self, document: SemanticDocument) -> SemanticDocument:
        """Check a document against this bundle's versions and signatures."""

        known_types = set(self.types)
        for rule in document.rules:
            for variable in rule.variables:
                if variable.type not in known_types:
                    raise ValueError(
                        f"rule variable {variable.id!r} uses undeclared type "
                        f"{variable.type!r}"
                    )
        for entity in document.entities:
            if entity.type not in known_types:
                raise ValueError(
                    f"entity {entity.id!r} uses undeclared type {entity.type!r}"
                )
        if self.ontology_versions != document.parser.ontology_versions:
            raise ValueError(
                "ontology signature versions do not match parser provenance"
            )
        for assertion in document.assertions:
            result = self.validate_assertion(assertion)
            if not result.ok:
                raise ValueError(result.errors[0])
        for rule in document.rules:
            for literal in (*rule.antecedents, *rule.consequents):
                result = self.validate_assertion(literal)
                if not result.ok:
                    raise ValueError(result.errors[0])
        return document

    def alias_map(self) -> dict[str, str]:
        """Map every alias name to its canonical predicate name."""

        result: dict[str, str] = {}
        for predicate in self.predicates:
            for alias in predicate.aliases:
                result[alias] = predicate.name
            if predicate.canonical_of is not None:
                result[predicate.name] = predicate.canonical_of
        return result

    def validate_assertion(self, assertion: SemanticAssertion) -> ValidationResult:
        """Return ``{ok, errors}`` for one assertion against this bundle."""

        signatures = self.signatures()
        if assertion.predicate == "ProvisionalRelation":
            assert assertion.provisional_relation_id is not None
            if assertion.provisional_relation_id in signatures:
                return ValidationResult(
                    ok=False,
                    errors=("provisional relation duplicates a catalog predicate",),
                )
            return ValidationResult(ok=True)
        # Aliases are valid input vocabulary.  Validation is performed against
        # the canonical signature while normalization retains the source name
        # for a traceable AliasNormalize derivation.
        canonical = self.alias_map().get(assertion.predicate, assertion.predicate)
        expected = signatures.get(canonical)
        if expected is None:
            return ValidationResult(
                ok=False,
                errors=(
                    f"unknown predicate {assertion.predicate!r}; "
                    "use ProvisionalRelation",
                ),
            )
        errors: list[str] = []
        if len(assertion.argument_types) != len(expected):
            errors.append(
                f"predicate {assertion.predicate!r} expects argument types "
                f"{[sorted(s) for s in expected]!r}, received "
                f"{list(assertion.argument_types)!r}"
            )
        else:
            for observed, allowed in zip(
                assertion.argument_types, expected, strict=True
            ):
                if observed not in allowed:
                    errors.append(
                        f"predicate {assertion.predicate!r} expects argument types "
                        f"{[sorted(s) for s in expected]!r}, received "
                        f"{list(assertion.argument_types)!r}"
                    )
                    break
        return ValidationResult(ok=not errors, errors=tuple(errors))

    def canonical_json(self) -> str:
        """Serialize the validated bundle as a stable JSON artifact."""

        return json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def load_json(cls, path: str | Path) -> OntologyBundle:
        """Load and validate a bundle supplied by a caller."""

        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
