"""Execute the complete reproducibility pipeline in dependency order."""

import subprocess
import sys
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STEPS = [
    ["src", "data_prep.py"],
    ["src", "classical_baselines.py"],
    ["src", "quantum_dense_angle.py"],
    ["src", "quantum_amplitude.py"],
    ["src", "quantum_reuploading.py"],
    ["src", "quantum_angle_8q.py"],
    ["src", "evaluate.py"],
    ["src", "feature_ablation.py"],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Execute data preparation and every model/training script.",
    )
    args = parser.parse_args()

    if not args.retrain:
        print("Running cache-first verification (saved artifacts; use --retrain for training).", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_verification.py", "-q"],
            cwd=ROOT,
            check=True,
        )
        return

    for relative_parts in STEPS:
        script = ROOT.joinpath(*relative_parts)
        print(f"Running {script.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_verification.py", "-q"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
