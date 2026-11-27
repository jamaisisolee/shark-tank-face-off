"""Collect the key result tables and figures into the committed results/ folder (B2.3).

The pipeline writes its outputs to git-ignored places (data/results/<group>/ and figures/), because
data/ holds copyrighted footage and figures/ holds the paper's private PDFs. This script copies the
small, shareable summaries into results/ so the numbers and plots behind every paper claim are in
the repository. It makes no new choices and re-scores nothing: it only copies files.

    uv run python scripts/plot_k_curve.py        # (re)build the figures first, if needed
    uv run python scripts/plot_identity_norm.py  # also writes results/tables/identity_norm.*
    uv run python scripts/plot_confusion.py
    uv run python scripts/export_results.py

What is copied (see results/README.md for which paper table or figure each file feeds):
  results/tables/eval/<group>/<split>/   evaluate.py summaries (metrics, per-class, confusion)
  results/tables/leakage/                leakage_check.py runs on ViT-B/16 features
  results/tables/error_analysis/<split>/ error_analysis.py summaries
  results/tables/rq2/                    rq2.py frozen runs: metrics only (not the --placeholder test runs)
  results/figures/                       PNGs of the paper's result figures

Left out on purpose:
  - face_grid_* figures: crops from copyrighted TV footage (team decision D5 pending);
  - rq2 *_pitches.csv: one row per identifiable pitch (season, deal, derived gender), i.e. data
    about real people rather than a result (same D5 decision);
  - PDFs: the paper's vector figures stay private with the paper;
  - leakage SYNTHETIC_* and rq2 PLACEHOLDER_*: pipeline self-tests on fake data, not results.

An export stops if an upstream folder is missing a previously published result. Files are copied
through temporary paths before replacing published copies. results/README.md and the analysis
tables that other scripts write straight into results/tables/ (e.g. identity_norm.*) are untouched.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT  # noqa: E402

RES = ROOT / "results"
FIG_SRC = ROOT / "figures"
# Where the pipeline writes (data/results/<group>/), then the copies the team shared at the repo
# root (eval/, leakage/, ...). The first location with matching files wins.
SOURCE_ROOTS = [ROOT / "data" / "results", ROOT]

TABLE_GROUPS = {  # group -> glob patterns relative to the group folder
    "eval": ["*/*/summary.md", "*/*/metrics.csv", "*/*/per_class.csv", "*/*/confusion.csv",
             "validation/summary.md", "validation/metrics.csv", "validation/per_class.csv",
             "validation/confusion.csv"],
    "leakage": ["ViT-B-16_*.md", "ViT-B-16_*.csv", "RN50_*.md", "RN50_*.csv"],
    "error_analysis": ["*/summary.md", "*/by_subgroup.csv", "*/recall_by_class.csv",
                       "*/confusion.csv"],
    "rq2": ["frozen_primary.md", "frozen_primary.csv", "frozen_presentation.md",
            "frozen_presentation.csv"],
}
FIGURES = [  # figures/<name>.png -> results/figures/<name>.png
    "k_curve", "k_curve_backbones", "identity_norm", "confusion_test_random",
    "confusion_test_targeted", "phase4_k_sweep", "feature_map", "human_vs_model", "leakage_norm",
]


def find_source(group: str, patterns: list[str]) -> tuple[Path, list[Path]]:
    """First source folder that holds files matching the group's patterns (an empty or partial
    pipeline folder, e.g. one made by a later scoring run, must not shadow the shared copies)."""
    dst = RES / "tables" / group
    published = {f.relative_to(dst) for f in dst.rglob("*") if f.is_file()}
    for base in SOURCE_ROOTS:
        src = base / group
        files = sorted({f for p in patterns for f in src.glob(p) if f.is_file()}) if src.is_dir() else []
        if files and published <= {f.relative_to(src) for f in files}:
            return src, files
    raise SystemExit(f"'{group}': no complete source found in {[str(b / group) for b in SOURCE_ROOTS]}")


def copy_file(src: Path, dst: Path) -> None:
    """Keep the published copy intact if copying fails."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    pending = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copy2(src, pending)
        pending.replace(dst)
    finally:
        pending.unlink(missing_ok=True)


def export_tables() -> int:
    n = 0
    sources = {group: find_source(group, patterns) for group, patterns in TABLE_GROUPS.items()}
    for group in TABLE_GROUPS:
        src, files = sources[group]
        dst = RES / "tables" / group
        for f in files:
            out = dst / f.relative_to(src)
            copy_file(f, out)
        print(f"tables/{group:15s} {len(files):3d} files  from {src.relative_to(ROOT)}/")
        n += len(files)
    return n


def export_figures() -> int:
    dst = RES / "figures"
    missing = [name for name in FIGURES if not (FIG_SRC / f"{name}.png").exists()]
    if missing:
        raise SystemExit(f"missing figures/{missing}.png: run the plot_*.py scripts first")
    for name in FIGURES:
        copy_file(FIG_SRC / f"{name}.png", dst / f"{name}.png")
    print(f"figures/                {len(FIGURES):3d} files  from figures/")
    return len(FIGURES)


def main() -> None:
    n = export_tables() + export_figures()
    size = sum(f.stat().st_size for f in RES.rglob("*") if f.is_file()) / 1e6
    print(f"\n{n} files exported; results/ is {size:.1f} MB")


if __name__ == "__main__":
    main()
