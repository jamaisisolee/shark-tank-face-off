"""Run the six Jan–Alissa adjudication rounds in sequence, with resume support."""

import subprocess
import sys
from pathlib import Path

from adjudicate import both, decided


ROOT = Path(__file__).resolve().parent.parent
ROUNDS = (
    ("2", "label_round2.csv"),
    ("3", "label_rare1.csv"),
    ("4", "label_rare2.csv"),
    ("5", "label_fear1.csv"),
    ("6", "label_sad1.csv"),
    ("7", "label_fear_only.csv"),
)


def remaining(rnd: str, sample: str) -> int:
    pair = both("jan", "alissa", rnd, f"annotations/{sample}")
    disagreements = set(pair.loc[pair.label_jan != pair.label_alissa, "face_id"])
    saved = set(decided(ROOT / f"annotations/labels/adjudicated_{rnd}.csv").index)
    return len(disagreements - saved)


def main() -> None:
    for rnd, sample in ROUNDS:
        left = remaining(rnd, sample)
        if not left:
            print(f"Round {rnd} complete")
            continue
        print(f"\nRound {rnd}: {left} decisions remaining", flush=True)
        command = [
            sys.executable, str(ROOT / "scripts/adjudicate.py"),
            "--decisions-only", "--round", rnd, "--annotators", "jan", "alissa",
            "--sample", f"annotations/{sample}",
        ]
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
        left = remaining(rnd, sample)
        if left:
            print(f"Paused with {left} decisions left in Round {rnd}. Re-run this command to resume.")
            return
    print("All six rounds complete. Send adjudicated_2.csv through adjudicated_7.csv to Jan.")


if __name__ == "__main__":
    main()
