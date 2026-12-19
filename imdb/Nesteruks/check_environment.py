"""Verify project dependencies and shared loader imports without running a download."""
import importlib
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent


def main():
    print(f"Python {sys.version.split()[0]}: {sys.executable}")
    missing = []
    for name in ("pandas", "numpy", "scipy", "pyarrow", "sklearn", "matplotlib", "seaborn", "datasets", "joblib", "streamlit", "PySide6"):
        try:
            module = importlib.import_module(name)
            print(f"  OK {name}: {getattr(module, '__version__', 'installed')}")
        except ImportError as exc:
            print(f"  FAILED {name}: {exc}")
            missing.append(name)
    if missing:
        print("Install requirements.txt into the interpreter printed above.")
        return 1
    shared = runpy.run_path(str(ROOT.parent / "load_data.py"), run_name="check_shared_loader")
    assert callable(shared["get_imdb_data"])
    print("  OK shared imdb/load_data.py imports (no download or shared-folder writes)")
    model = ROOT / "artifacts/full/model.joblib"
    if model.exists():
        import joblib
        result = joblib.load(model).predict_proba(["A wonderful, beautifully acted movie."])
        assert result.shape == (1, 2)
        print("  OK saved model loads and predicts")
    print("Environment ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
