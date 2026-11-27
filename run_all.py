"""Execute the complete reproducibility pipeline in dependency order."""

import subprocess
import sys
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
]


def main():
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
