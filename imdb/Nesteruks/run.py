"""Run with any Python: selects the prepared project environment automatically."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="app",
                        choices=["app", "web", "predict", "train", "quick", "test", "report", "check"])
    args = parser.parse_args()
    candidates = [ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python", ROOT / ".runtime/python.exe"]
    python = next((str(path) for path in candidates if path.exists()), sys.executable)
    commands = {
        "app": [str(ROOT / "app.py")],
        "web": ["-m", "streamlit", "run", str(ROOT / "web_app.py"), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        "predict": [str(ROOT / "predict.py")],
        "train": [str(ROOT / "train.py")],
        "quick": [str(ROOT / "train.py"), "--quick"],
        "test": ["-m", "unittest", "discover", "-s", "tests", "-v"],
        "report": [str(ROOT / "refresh_report.py")],
        "check": [str(ROOT / "check_environment.py")],
    }
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
               HF_HOME=str(ROOT / ".cache/huggingface"))
    print(f"Using Python: {python}", flush=True)
    try:
        return subprocess.call([python, *commands[args.task]], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
