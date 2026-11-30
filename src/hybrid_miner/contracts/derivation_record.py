"""Compact, deterministic trace for one S2 rule application."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DERIVATION_RECORD_CONTRACT_VERSION: Literal["derivation-record-v3"] = "derivation-record-v3"

OperatorName = Literal[
    "AliasNormalize", "ContradictionCheck", "TemporalOrder",
    "FSMTransition", "CardinalityDecrease", "ProgramDesugar",
]


class DerivationRecord(BaseModel):
    """A content-addressed derived atom, its inputs, and source evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["derivation-record-v3"] = DERIVATION_RECORD_CONTRACT_VERSION
    derivation_id: str
    premises: tuple[str, ...] = Field(min_length=1)
    rule: OperatorName
    operator_version: str
    result_atom: str
    source_evidence_ids: tuple[str, ...] = ()
    ops: int = Field(ge=0)

    @field_validator("derivation_id", "operator_version", "result_atom")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("derivation fields cannot be empty")
        return value

    @field_validator("premises", "source_evidence_ids")
    @classmethod
    def unique_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item.strip() for item in value) or len(value) != len(set(value)):
            raise ValueError("derivation IDs must be nonempty and unique")
        return value

    @classmethod
    def create(
        cls,
        *,
        premises: tuple[str, ...],
        rule: OperatorName,
        operator_version: str,
        result_atom: str,
        source_evidence_ids: tuple[str, ...] = (),
        ops: int,
    ) -> DerivationRecord:
        """Build a stable ID from all information that explains the result."""

        sources = tuple(sorted(set(source_evidence_ids)))
        identity = {
            "operator_version": operator_version,
            "premises": premises,
            "result_atom": result_atom,
            "rule": rule,
            "source_evidence_ids": sources,
        }
        payload = json.dumps(identity, separators=(",", ":"), sort_keys=True)
        return cls(
            derivation_id="derivation:" + hashlib.sha256(payload.encode()).hexdigest(),
            premises=premises,
            rule=rule,
            operator_version=operator_version,
            result_atom=result_atom,
            source_evidence_ids=sources,
            ops=ops,
        )

    def with_sources(self, source_evidence_ids: tuple[str, ...]) -> DerivationRecord:
        return self.create(
            premises=self.premises,
            rule=self.rule,
            operator_version=self.operator_version,
            result_atom=self.result_atom,
            source_evidence_ids=source_evidence_ids,
            ops=self.ops,
        )

    def to_canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), allow_nan=False,
            separators=(",", ":"), sort_keys=True,
        )

    @classmethod
    def from_canonical_json(cls, payload: str) -> DerivationRecord:
        """Load only the compact v3 write contract."""

        return cls.model_validate_json(payload)
