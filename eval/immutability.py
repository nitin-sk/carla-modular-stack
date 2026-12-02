"""Guard for Python tools that write into results folders (D-018).

A finalized real run (MANIFEST.sha256 present, made read-only by eval/finalize_run.sh) must never be
written to. Re-analysis of such a run goes to results/scratch/ via --out.
"""

from __future__ import annotations

from pathlib import Path


def assert_writable(target: str | Path) -> None:
    """Raise if `target` (a file or directory) lies inside a finalized run."""
    p = Path(target).resolve()
    for d in [p, *p.parents]:
        if (d / "MANIFEST.sha256").exists():
            raise PermissionError(
                f"{target} is inside the finalized (immutable) run {d}. "
                "Write re-analysis to results/scratch/… with --out, or unlock it deliberately (D-018).")
