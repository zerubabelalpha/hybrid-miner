"""S2 derivation write schema for bounded symbolic operators.

A ``DerivationRecord`` captures one application of a reasoning primitive:
its premises (stable ``atom:`` IDs), the derived result, the operator and
its version, the resource cost, and a back-link to the extraction hypotheses
that ultimately ground it.

``derivations.jsonl`` is a reserved output artifact — always produced by
S2-mode pipeline runs, empty (or omitted) in S1.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DERIVATION_RECORD_CONTRACT_VERSION: Literal["derivation-record-v2"] = (
    "derivation-record-v2"
)

OperatorName = Literal[
    "AliasNormalize",
    "ContradictionCheck",
    "TemporalOrder",
    "FSMTransition",
    "CardinalityDecrease",
    "ProgramDesugar",
]

SemanticMode = Literal["S1", "S2", "S3"]


class DerivationRecord(BaseModel):
    """One bounded-operator derivation and its provenance back-link."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # v2 deliberately has no wall-clock field.  A derivation is a pure,
    # content-addressed explanation and must serialize identically on a rerun.
    contract_version: Literal["derivation-record-v2"] = DERIVATION_RECORD_CONTRACT_VERSION
    derivation_id: str
    premises: tuple[str, ...] = Field(min_length=1)
    rule_or_computation: OperatorName
    operator_version: str
    result_atom_id: str
    result_atom: str
    linked_extraction_hypothesis_ids: tuple[str, ...] = ()
    resource_cost: dict[str, Any]
    status: Literal["derived", "invented"] = "derived"
    semantic_mode: SemanticMode

    @field_validator(
        "derivation_id",
        "operator_version",
        "result_atom_id",
        "result_atom",
    )
    @classmethod
    def validate_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("derivation field cannot be empty")
        return value

    @field_validator("premises", "linked_extraction_hypothesis_ids")
    @classmethod
    def validate_id_tuple(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not item.strip():
                raise ValueError("derivation id tuples cannot contain empty values")
        if len(set(value)) != len(value):
            raise ValueError("derivation id tuples cannot contain duplicates")
        return value

    def to_canonical_json(self) -> str:
        """Serialize deterministically for caches, logs, and reproducibility."""

        return json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def create(
        cls,
        *,
        premises: tuple[str, ...],
        rule_or_computation: OperatorName,
        operator_version: str,
        result_atom_id: str,
        result_atom: str,
        linked_extraction_hypothesis_ids: tuple[str, ...] = (),
        resource_cost: dict[str, Any] | None = None,
        status: Literal["derived", "invented"] = "derived",
        semantic_mode: SemanticMode = "S2",
    ) -> DerivationRecord:
        """Build a deterministic, content-addressed derivation record.

        ``derivation_id`` identifies an *application of a rule*, not merely
        its result atom.  This keeps two explanations for the same atom
        distinguishable while remaining stable across identical runs.
        """

        links = tuple(sorted(set(linked_extraction_hypothesis_ids)))
        identity = {
            "operator_version": operator_version,
            "premises": list(premises),
            "result_atom": result_atom,
            "rule_or_computation": rule_or_computation,
            "source_evidence_ids": list(links),
            "status": status,
        }
        encoded = json.dumps(identity, separators=(",", ":"), sort_keys=True)
        derivation_id = "derivation:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return cls(
            derivation_id=derivation_id,
            premises=premises,
            rule_or_computation=rule_or_computation,
            operator_version=operator_version,
            result_atom_id=result_atom_id,
            result_atom=result_atom,
            linked_extraction_hypothesis_ids=links,
            resource_cost=resource_cost or {"ops": 0},
            status=status,
            semantic_mode=semantic_mode,
        )

    def with_source_evidence(
        self, evidence_ids: tuple[str, ...]
    ) -> DerivationRecord:
        """Return this derivation with its source evidence links populated."""

        return self.create(
            premises=self.premises,
            rule_or_computation=self.rule_or_computation,
            operator_version=self.operator_version,
            result_atom_id=self.result_atom_id,
            result_atom=self.result_atom,
            linked_extraction_hypothesis_ids=evidence_ids,
            resource_cost=self.resource_cost,
            status=self.status,
            semantic_mode=self.semantic_mode,
        )

    @classmethod
    def from_canonical_json(cls, payload: str) -> DerivationRecord:
        """Deserialize v2, or upgrade a legacy v1 record in memory."""

        data = json.loads(payload)
        if data.get("contract_version") != "derivation-record-v1":
            return cls.model_validate(data)
        return cls.create(
            premises=tuple(data["premises"]),
            rule_or_computation=data["rule_or_computation"],
            operator_version=data["operator_version"],
            result_atom_id=data["result_atom_id"],
            result_atom=data["result_atom"],
            linked_extraction_hypothesis_ids=tuple(
                data.get("linked_extraction_hypothesis_ids", ())
            ),
            resource_cost=data.get("resource_cost", {"ops": 0}),
            status=data.get("status", "derived"),
            semantic_mode=data.get("semantic_mode", "S2"),
        )
