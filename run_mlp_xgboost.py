import subprocess
import sys
from pathlib import Path


def run_script(script_path: Path, cwd: Path) -> None:
    """Run a Python script as a subprocess and exit if it fails."""
    print(f"\n=== Running {script_path.name} ===")
    completed = subprocess.run([sys.executable, str(script_path)], cwd=cwd)

    if completed.returncode != 0:
        print(f"{script_path.name} failed with exit code {completed.returncode}")
        sys.exit(completed.returncode)


if __name__ == "__main__":
    # This file lives in: application/models/advance
    # We want to run the training scripts from the parent "models" directory
    # so their relative paths like "../data/..." keep working.
    advance_dir = Path(__file__).resolve().parent
    models_dir = advance_dir.parent

    mlp_script = advance_dir / "training_mlp.py"
    xgb_script = advance_dir / "training_xgboost.py"

    # Run both scripts sequentially
    run_script(mlp_script, cwd=models_dir)
    run_script(xgb_script, cwd=models_dir)

    print("\n=== Finished running MLP and XGBoost ===")

