"""Read official IMDB splits; every cache stays in this submission directory."""
from pathlib import Path
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URL = "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/{split}-00000-of-00001.parquet"


def load_data():
    DATA.mkdir(exist_ok=True)
    frames = []
    for split in ("train", "test"):
        path = DATA / f"{split}.parquet"
        if not path.exists():
            print(f"Downloading official IMDB {split} split…", flush=True)
            temporary = path.with_suffix(".part")
            try:
                with urllib.request.urlopen(URL.format(split=split), timeout=120) as response:
                    with temporary.open("wb") as target:
                        while block := response.read(1024 * 1024):
                            target.write(block)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        frame = pd.read_parquet(path, columns=["text", "label"])
        if len(frame) != 25000 or set(frame.label.unique()) != {0, 1} or frame.text.isna().any():
            raise ValueError(f"Invalid official {split} split in {path}")
        frames.append(frame)
    return frames
