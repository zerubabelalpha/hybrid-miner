"""Mine support from facts admitted by the PeTTa ingress gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hybrid_miner.ingestion.petta_gate import GateResult, gate_emitted_facts
from hybrid_miner.mining.petta_runner import (
    MiningRun,
    mine_support,
    write_support_jsonl,
)
from hybrid_miner.ontology import OntologyBundle


class AdmissionRejected(ValueError):
    """No graph survived admission; no mining run was started."""


@dataclass(frozen=True, slots=True)
class AdmittedSupportRun:
    admission: GateResult
    mining: MiningRun
    support_path: Path
    combined_atoms_path: Path | None = None
    derived_atom_count: int = 0
    derivation_count: int = 0


def mine_admitted_support(
    *,
    bundle: OntologyBundle,
    documents_path: str | Path,
    emitted_atoms_path: str | Path,
    metadata_path: str | Path,
    provenance_path: str | Path,
    petta_root: str | Path,
    miner_root: str | Path,
    admitted_atoms_path: str | Path,
    quarantine_path: str | Path,
    support_path: str | Path,
    admission_path: str | Path | None = None,
    min_support: int = 2,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
    semantic_mode: Literal["S1", "S2", "S3"] = "S1",
    derived_atoms_path: str | Path | None = None,
    derivations_path: str | Path | None = None,
    combined_output_path: str | Path | None = None,
    combined_admission_path: str | Path | None = None,
) -> AdmittedSupportRun:
    """Admit emitted facts, then mine only the returned admitted graph.

    This is the integrated entry point. The raw-graph mining CLI remains
    available separately for standalone use of hybrid-miner.

    When *semantic_mode* is S2/S3 and *derived_atoms_path* is supplied, the
    derived atoms are concatenated with the gated facts before mining.  In S1
    (or when *derived_atoms_path* is None) behavior is byte-identical to the
    S1-only path.
    """

    manifest = (
        Path(admission_path)
        if admission_path is not None
        else Path(admitted_atoms_path).with_suffix(".admission.json")
    )
    paths = (
        documents_path,
        emitted_atoms_path,
        metadata_path,
        provenance_path,
        admitted_atoms_path,
        quarantine_path,
        support_path,
        manifest,
    )
    if len({Path(path).resolve() for path in paths}) != len(paths):
        raise ValueError("integrated mining input and output paths must differ")
    output = Path(support_path)
    if output.exists():
        raise FileExistsError(f"support output already exists: {output}")
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 1
    ):
        raise ValueError("min_support must be a positive integer")

    merge_derived = (
        semantic_mode in ("S2", "S3")
        and derived_atoms_path is not None
    )
    combined_path: Path | None = None
    if combined_output_path is not None:
        combined_path = Path(combined_output_path)
    combined_admission: Path | None = None
    if combined_admission_path is not None:
        combined_admission = Path(combined_admission_path)
    if merge_derived and (combined_path is None or combined_admission is None):
        raise ValueError(
            "S2/S3 with derived atoms requires --combined-output and "
            "--combined-admission"
        )

    admission = gate_emitted_facts(
        bundle=bundle,
        documents_path=documents_path,
        admission_path=manifest,
        atoms_path=emitted_atoms_path,
        metadata_path=metadata_path,
        provenance_path=provenance_path,
        petta_root=petta_root,
        accepted_path=admitted_atoms_path,
        rejected_path=quarantine_path,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    if not admission.facts:
        raise AdmissionRejected(
            f"PeTTa admitted no facts; mining did not start. "
            f"Inspect {admission.rejected_path}"
        )

    derived_count = 0
    derivation_count = 0
    mining_atoms_path = admission.atoms_path

    if merge_derived:
        assert derived_atoms_path is not None
        derived_path = Path(derived_atoms_path)
        if not derived_path.is_file():
            raise FileNotFoundError(f"derived atoms not found: {derived_path}")
        if combined_path is not None and combined_path.exists():
            raise FileExistsError(f"combined output already exists: {combined_path}")
        gated_text = admission.atoms_path.read_text(encoding="utf-8")
        derived_text = derived_path.read_text(encoding="utf-8")
        derived_lines = [
            line for line in derived_text.splitlines() if line
        ]
        derived_count = len(derived_lines)
        gated_sha = hashlib.sha256(admission.atoms_path.read_bytes()).hexdigest()
        derived_sha = hashlib.sha256(derived_path.read_bytes()).hexdigest()
        if derivations_path is not None:
            deriv_file = Path(derivations_path)
            if deriv_file.is_file():
                derivation_count = sum(
                    1 for line in deriv_file.read_text(encoding="utf-8").splitlines()
                    if line
                )
        combined_content = gated_text
        if gated_text and not gated_text.endswith("\n"):
            combined_content += "\n"
        combined_content += "\n".join(derived_lines)
        if derived_lines:
            combined_content += "\n"
        assert combined_path is not None
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_path.write_text(combined_content, encoding="utf-8", newline="\n")
        combined_sha = hashlib.sha256(combined_content.encode("utf-8")).hexdigest()
        assert combined_admission is not None
        combined_admission.parent.mkdir(parents=True, exist_ok=True)
        combined_admission.write_text(
            json.dumps(
                {
                    "semantic_mode": semantic_mode,
                    "gated_facts_sha256": gated_sha,
                    "derived_atoms_sha256": derived_sha,
                    "combined_graph_sha256": combined_sha,
                    "derived_atom_count": derived_count,
                    "derivation_count": derivation_count,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        mining_atoms_path = combined_path

    mining = mine_support(
        atoms_path=mining_atoms_path,
        petta_root=petta_root,
        miner_root=miner_root,
        min_support=min_support,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    return AdmittedSupportRun(
        admission,
        mining,
        write_support_jsonl(mining, output),
        combined_atoms_path=combined_path if merge_derived else None,
        derived_atom_count=derived_count,
        derivation_count=derivation_count,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_miner.mining.admitted_support"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--admission-output", type=Path)
    parser.add_argument("--emitted-atoms", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--petta-root", type=Path, required=True)
    parser.add_argument("--miner-root", type=Path, required=True)
    parser.add_argument("--admitted-output", type=Path, required=True)
    parser.add_argument("--quarantine-output", type=Path, required=True)
    parser.add_argument("--support-output", type=Path, required=True)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--swipl", default="swipl")
    parser.add_argument(
        "--semantic-mode",
        choices=["S1", "S2", "S3"],
        default="S1",
        help="S1=extraction-only (default), S2=merge derived atoms, S3=allow invented",
    )
    parser.add_argument("--derived-atoms", type=Path)
    parser.add_argument("--derivations", type=Path)
    parser.add_argument("--combined-output", type=Path)
    parser.add_argument("--combined-admission", type=Path)
    options = parser.parse_args(argv)
    try:
        result = mine_admitted_support(
            bundle=OntologyBundle.load_json(options.bundle),
            documents_path=options.documents,
            admission_path=options.admission_output,
            emitted_atoms_path=options.emitted_atoms,
            metadata_path=options.metadata,
            provenance_path=options.provenance,
            petta_root=options.petta_root,
            miner_root=options.miner_root,
            admitted_atoms_path=options.admitted_output,
            quarantine_path=options.quarantine_output,
            support_path=options.support_output,
            min_support=options.min_support,
            swipl=options.swipl,
            semantic_mode=options.semantic_mode,
            derived_atoms_path=options.derived_atoms,
            derivations_path=options.derivations,
            combined_output_path=options.combined_output,
            combined_admission_path=options.combined_admission,
        )
    except AdmissionRejected as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        f"PeTTa admitted: {result.admission.accepted} evidence entries, "
        f"{result.admission.facts} facts -> {result.admission.atoms_path}"
    )
    print(f"Support records: {len(result.mining.records)} -> {result.support_path}")
    print(
        f"Documents: {result.admission.accepted_documents} accepted, "
        f"{result.admission.rejected_documents} quarantined"
    )
    print(f"Admission selection: {result.admission.admission_path}")
    print(f"Graph SHA-256: {result.mining.graph_sha256}")
    if result.combined_atoms_path is not None:
        print(
            f"Combined graph: {result.derived_atom_count} derived atoms, "
            f"{result.derivation_count} derivations -> "
            f"{result.combined_atoms_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
