"""Validate user uploads and keep copies inside this project."""
from datetime import datetime
from pathlib import Path
import pandas as pd
from core import clean_text

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024


def read_reviews(path, labeled=False):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("That file is too big. Please choose a file smaller than 20 MB.")
    if path.suffix.lower() == ".txt" and not labeled:
        frame = pd.DataFrame({"text": [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]})
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        if "text" not in frame or frame.columns.duplicated().any():
            raise ValueError("Your CSV needs a column called text, with one review in each row.")
    else:
        raise ValueError("Choose a CSV file" + (" with text and label columns." if labeled else " or a TXT file with one review per line."))
    if not 1 <= len(frame) <= 50000:
        raise ValueError("Please include between 1 and 50,000 reviews.")
    if not frame.text.map(lambda value: isinstance(value, str) and bool(clean_text(value)) and len(value) <= 100000).all():
        raise ValueError("Each row needs a review with some words, under 100,000 characters.")
    if labeled:
        if "label" not in frame:
            raise ValueError("To teach the model, add a label column: 1 = liked it, 0 = did not like it.")
        labels = frame.label.astype(str).str.strip().str.lower().map({"0": 0, "1": 1, "positive": 1, "negative": 0})
        if labels.isna().any():
            raise ValueError("Labels must be 1 or positive for liked it, and 0 or negative for did not like it.")
        frame = frame.assign(label=labels.astype(int), _clean=frame.text.map(clean_text))
        if (frame.groupby("_clean").label.nunique() > 1).any():
            raise ValueError("The same review has two different labels. Please fix that before teaching.")
        frame = frame.drop_duplicates("_clean").drop(columns="_clean")
        if len(frame) < 100 or frame.label.value_counts().reindex([0, 1], fill_value=0).min() < 25:
            raise ValueError("Teaching needs at least 100 different reviews, with at least 25 liked and 25 disliked. More examples usually help.")
        frame = frame[["text", "label"]]
    return frame.reset_index(drop=True)


def store_training_upload(path):
    frame = read_reviews(path, labeled=True)
    folder = ROOT / "data/imports"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (datetime.now().strftime("reviews-%Y%m%d-%H%M%S-%f") + ".csv")
    frame.to_csv(target, index=False)
    return target, len(frame)


def custom_splits(path):
    from sklearn.model_selection import train_test_split
    frame = read_reviews(path, labeled=True)
    train, test = train_test_split(frame, test_size=0.2, stratify=frame.label, random_state=42)
    return train.reset_index(drop=True), test.reset_index(drop=True)
