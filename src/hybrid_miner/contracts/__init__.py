"""Versioned data contracts shared with semantic parsers and runtime consumers."""

from hybrid_miner.contracts.derivation_record import (
    DerivationRecord,
    DERIVATION_RECORD_CONTRACT_VERSION,
)
from hybrid_miner.contracts.pattern_record import (
    PatternProvenance,
    PatternRecord,
    PatternRecordError,
    validate_derivation_pattern_record,
    validate_extraction_pattern_record,
)
from hybrid_miner.contracts.pattern_record import (
    SourceSpan as PatternSourceSpan,
)
from hybrid_miner.contracts.semantic_document import (
    EntityRecord,
    ParserProvenance,
    RuleLiteral,
    RuleVariable,
    SemanticAssertion,
    SemanticDocument,
    SemanticRule,
    SourceSpan,
)

__all__ = [
    "EntityRecord",
    "ParserProvenance",
    "RuleLiteral",
    "RuleVariable",
    "SemanticAssertion",
    "SemanticDocument",
    "SemanticRule",
    "SourceSpan",
    "PatternProvenance",
    "PatternRecord",
    "PatternRecordError",
    "PatternSourceSpan",
    "validate_extraction_pattern_record",
    "validate_derivation_pattern_record",
    "DerivationRecord",
    "DERIVATION_RECORD_CONTRACT_VERSION",
]
