"""Run Z3 SMT2 invariant proofs with strict timeout enforcement."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_PROOFS_DIR = Path(__file__).resolve().parent
_PROOFS = (
    _PROOFS_DIR / "roi_align_bounds.smt2",
    _PROOFS_DIR / "resize_weights.smt2",
    _PROOFS_DIR / "bounded_cache.smt2",
    _PROOFS_DIR / "component_union.smt2",
)


@pytest.mark.parametrize("proof", _PROOFS, ids=[path.name for path in _PROOFS])
def test_z3_invariant_proof_is_unsat(proof: Path) -> None:
    """Verify every negated invariant query returns ``unsat`` under a 15 s Z3 timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver is not installed on PATH")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    results = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert results == ["unsat"]
