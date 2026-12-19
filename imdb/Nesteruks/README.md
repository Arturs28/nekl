# Nesteruks · Review Studio

A native Python desktop app with a clean, Apple-inspired interface for English movie-review sentiment. Includes new-data uploads, background training, batch predictions, charts and a simple guide. Built to satisfy [the assignment](../RULES.md).

## Start here

**Double-click `run.cmd` in File Explorer. Review Studio opens as its own desktop window. No browser or local server is needed.**

The app has five simple screens:

| Screen | What you do |
|---|---|
| **Test a review** | Type an English movie review or choose an example. Click **Read my review** to see a guess and the words behind it. |
| **Check a file** | Choose a CSV with a `text` column, or a TXT with one review per line. Check many reviews together and save their answers. |
| **Teach the model** | Use the original reviews or upload your own labeled CSV. Click **Start learning**. It tries seven recipes and saves a new model separately. |
| **See the results** | See real scores, charts, learning experiments and confident mistakes inside the app. |
| **How it works** | A short, simple explanation with examples of the original data. |

For teaching uploads, use `text,label` columns. Labels are **1 = liked it**, **0 = did not like it** (`positive`/`negative` also accepted). You need at least **100 different reviews**, including **25 of each class**. The app checks blanks, duplicate/conflicting labels and file size (maximum 20 MB). Its example CSV demonstrates the format; it is deliberately too small to teach a useful model.

Custom data is split into **80% training / 20% hidden test**; 20% of training is reserved for validation during recipe selection. Identical cleaned reviews are deduplicated before splitting. A custom score is measured on its own exam and does not establish an improvement on the IMDB benchmark. After learning, click **Use the new model**; **Use the original model** switches back. Training runs stay separate and never overwrite the original model or submission report. **Stop learning** cancels a lesson. Reviews can still be checked during training.

Your input files are read, never edited. Teaching uploads are copied into `data/imports`, new models/reports into `artifacts/runs`, exported answers and chart pictures into `exports`, and the selected-model preference into `.cache`. All of those are inside this folder. Exported CSV text is escaped where necessary so spreadsheet applications do not execute review text as formulas. The first original-IMDB lesson may download the official dataset; prediction and custom-data training need no online AI service.

**Measured on all 25,000 official test reviews: 90.524% accuracy and 0.905365 F1.** The unigram baseline scored 88.808% accuracy and 0.887703 F1. The selected model makes 429 fewer test errors (2,369 versus 2,798).

## Results and optional assignment export

In Review Studio, choose **See the results** to view the charts and mistakes in the native window. **How it works** also includes five training examples.

For handing in or sharing the assignment, **[report/report.html](report/report.html)** remains an optional self-contained export. It includes every required chart, the baseline and final test metrics, all seven validation experiments, five randomly sampled training reviews before/after cleaning, and the three most confident mistakes with reviewed explanations. PNG and SVG figures sit beside it for presentations. The desktop app does not open or embed this HTML file.

![Top 15 positive and negative features](report/feature_importance.png)

## Run on this computer

**VS Code:** open `Nesteruks.code-workspace` using **File → Open Workspace from File**. It keeps the whole repository visible and selects the prepared `Nesteruks/.venv` interpreter for Python files, including `imdb/load_data.py`. Open a **new terminal** after switching workspaces. This environment includes `pandas`, `datasets`, `seaborn`, `PySide6` and the other dependencies. Choose **Nesteruks: Desktop app** under Run and Debug, or use **Run Python File** on `app.py`.

If an existing interpreter selection overrides the workspace default, use **Ctrl+Shift+P → Python: Select Interpreter → Enter interpreter path** and select `imdb/Nesteruks/.venv/Scripts/python.exe`.

**Quick launch:** double-click `run.cmd` to open the desktop window. It does not depend on PowerShell script policy or your global `python` command. The default global Python installation has no IMDB packages; use this prepared environment.

From PowerShell in `imdb/Nesteruks`:

```powershell
.\run.cmd app
```

The native desktop window opens. The launcher prefers the standard `.venv`; install `requirements.txt` there for all desktop features. The PowerShell launcher remains available with `powershell -ExecutionPolicy Bypass -File .\run.ps1 app`; this changes policy only for that process.

Other commands:

```powershell
.\run.cmd check       # Verify dependencies, shared loader imports and saved model
.\run.cmd predict     # Interactive console; type /quit to exit
.\run.cmd train       # Reproduce all experiments and regenerate the submission report
.\run.cmd test        # Unit and completed-run integration checks
.\run.cmd quick       # Smaller real-data smoke run, kept separate from full results
.\run.cmd report      # Refresh the report without retraining
.\run.cmd web         # Optional legacy browser dashboard
```

## Install on another computer

Use Python 3.12 or newer. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe app.py
```

`requirements-lock.txt` records the exact versions used for the supplied results on Windows/Python 3.12.8. The prepared VS Code environment uses Python 3.13.14 with the same model-library versions plus the shared loader's dependencies; its complete versions are in `requirements-workspace-lock.txt`. For a fresh install including the shared loader dependencies use `requirements.txt` or `requirements-workspace-lock.txt`.

The first training run downloads the official Stanford IMDB train and test Parquet files from Hugging Face into **this folder's `data/`**. Subsequent runs work offline. Expect several hundred MB for data and dependencies and additional memory for sparse text features; runtime depends on the computer. The measured seven validation fits took about 85 seconds combined, plus final refitting, download and report generation.

The shared `../load_data.py` is deliberately not called: it would create `imdb/data` outside the permitted folder. `data.py` loads the same official splits and confines downloads to `Nesteruks/data`. No other student's work or shared files are modified.

## Requirements checklist

| Assignment requirement | Implementation / evidence |
|---|---|
| Inspect 3–5 random training records | Five seed-42 samples in the HTML report and `report/training_samples.json` |
| Remove HTML, excess whitespace; normalize case | `core.clean_text`; sample before/after views; negation preserved |
| TF-IDF or counts and a baseline classifier | Unigram TF-IDF + logistic regression, 20,000-feature cap |
| Baseline test accuracy and F1 | `report/metrics.json`: `baseline_test`; HTML report |
| At least three improvements and two classifiers | Seven fixed experiments: bigrams, vocabulary, stopwords, Naive Bayes, NB-weighted logistic, rare terms/trigrams |
| Aim above 88–90% accuracy | **90.524%** final official test accuracy |
| Interactive review, prediction and `predict_proba` confidence | `predict.py`, `run.ps1 predict`, dashboard Review lab |
| Three most confident incorrect test predictions and explanations | `report/errors.json`, report and dashboard; detailed review notes in `review_notes.json` |
| Top 15 positive and 15 negative features; green/red horizontal bars | `report/feature_importance.png` / `.svg` |
| 2×2 confusion matrix | `report/confusion_matrix.png` / `.svg` |
| Experiment accuracy/F1 comparison chart | `report/experiments.png` / `.svg`; clearly labeled validation metrics |
| Optional word highlighting | HTML report and dashboard Text X-ray |
| Optional confidence histogram, ROC/PR, length analysis | `confidence`, `curves`, `review_length` figures |
| Extra reliability diagnostic | `calibration` figure and Brier score; no claim of calibrated confidence |
| Code and graphical report in own folder; no dataset in Git | Everything in `Nesteruks`; local `.gitignore` excludes data, runtime and model artifacts |

## Experimental protocol and measured results

The official 25,000 training reviews are split once, stratified, into 20,000 fitting and 5,000 validation reviews (`random_state=42`). Each pipeline learns its vocabulary, IDF and classifier only from its fitting set. Every experiment receives the same validation examples. **Validation F1 selects the winner.** That configuration is refit on all 25,000 training reviews. Only then are the winner and the fixed baseline evaluated on the official 25,000 test reviews. The test set does not select parameters or thresholds.

| Experiment | Vocabulary cap | N-grams | Validation accuracy | Validation F1 |
|---|---:|---|---:|---:|
| Logistic regression baseline | 20,000 | 1 | 89.78% | 0.8985 |
| Add bigrams | 20,000 | 1–2 | 90.32% | 0.9036 |
| **Larger vocabulary** | **100,000** | **1–2** | **90.66%** | **0.9071** |
| English stopword removal | 100,000 | 1–2 | 90.10% | 0.9022 |
| Multinomial Naive Bayes | 100,000 | 1–2 | 88.12% | 0.8800 |
| NB-weighted logistic regression | 100,000 | 1–2 | 90.34% | 0.9052 |
| NB weighting + trigrams, `min_df=3` | 200,000 | 1–3 | 90.22% | 0.9041 |

Except for the last experiment, `min_df=2`. Logistic regression uses `C=4`, liblinear, and up to 1,000 iterations. Naive Bayes uses `alpha=0.5`; NB feature ratios use smoothing `alpha=1`. All use sublinear term frequency. The last experiment changes several settings together, so its result cannot isolate an individual setting's effect.

Bigrams improve validation accuracy by 0.54 percentage points relative to the baseline. Increasing the vocabulary adds 0.34 points. Removing stopwords loses 0.56 points relative to the same bigram configuration without removal; the standard English list removes words such as “not.” Neither Naive Bayes nor NB-weighted logistic regression beats the larger-vocabulary logistic model in this protocol. More complex is not automatically better.

Final winner: **TF-IDF unigrams/bigrams, 100,000-feature cap, logistic regression**. Test ROC AUC is **0.96644** and Brier score **0.07555**. The report's reliability plot checks confidence quality; probabilities have not received a separate calibration fit. F1 uses the positive class (`label=1`); prediction threshold is fixed at 0.5. The official test labels remain unchanged, including suspicious cases.

## Three confident errors: what they teach

The full reviews, probabilities and signed contributions are in the report. Test indices are zero-based positions in the official split.

1. **#6245: negative label, positive prediction, 99.29% confidence.** The Killshot review recommends a rental and praises the film, actors and other titles. Positive signals include “wonderful,” “powerful,” and “love” (also present in titles). Attribution across several films is difficult, and a rating/text or annotation inconsistency is possible. The text does not support confidently claiming that sarcasm caused this error.
2. **#4118: negative label, positive prediction, 98.95% confidence.** The review explicitly calls the film one of the best and the final fight a masterpiece. Those phrases explain the prediction. The parenthetical criticism refers to other films. This looks inconsistent with the dataset label, but the original numeric rating is unavailable, so label noise remains a hypothesis.
3. **#20621: positive label, negative prediction, 98.84% confidence.** A Laurel and Hardy fan criticizes the contrived plot and disappointing finale while acknowledging some laughs. “Worst,” “pointless,” and “unfortunately” dominate. Mixed sentiment or rating/text mismatch could explain the discrepancy. The accidental bigram “love this” crosses the film title ANGORA LOVE and the next sentence: punctuation-stripping can create misleading phrase features.

These are errors against the official benchmark labels. Reviewing them does not change the model, labels, selected configuration or reported score. Notes are matched by review-text SHA-256, so a changed dataset or ordering cannot attach a note to the wrong text.

## Be ready to explain the code

**How do words become numbers?** The vectorizer tokenizes cleaned text into words and short phrases, learns a training vocabulary, counts occurrences using `1 + log(tf)`, multiplies by smoothed inverse document frequency and normalizes each review's vector. The result is sparse: words absent from a review occupy no stored entries.

**How does the classifier decide?** Logistic regression computes a weighted sum of these features plus an intercept, then converts that log-odds score to a probability. Positive coefficients favor positive sentiment; negative coefficients favor negative sentiment. A local explanation uses `feature value × coefficient`, which differs from the global coefficient chart. The tests verify that contributions plus the intercept reconstruct the predicted probability for all three classifier types.

**What does NB weighting add?** `NBLogistic` learns smoothed, normalized feature sums for positive and negative training documents, takes their log ratio, rescales TF-IDF features with it and fits logistic regression. Its effective coefficient is the logistic weight multiplied by that ratio. This is a separate experiment, not the selected final model.

**Why can it fail?** Short n-grams cannot reliably resolve long-distance negation, sarcasm, comparisons or the target of an opinion. Positive/negative word associations do not provide full language understanding. Movie-review training does not establish accuracy on other domains, languages or very short comments. There is no neutral class. Blank or entirely unknown input produces a useful warning rather than a misleading prediction.

## Files and reproducibility

- `core.py`: cleaning, pipelines, probabilities and exact feature contributions.
- `data.py`: atomic, folder-local downloads of the official train/test splits and schema checks.
- `train.py`: deterministic experiments, validation selection, final evaluation and report publication.
- `reports.py`: seven diagnostic figures, PNG/SVG exports and a portable escaped HTML report.
- `app.py` / `desktop.py`: native Review Studio window, file checking, background lessons and in-app results.
- `desktop_data.py`: upload validation, local copies and isolated custom-data splits.
- `web_app.py` / `predict.py`: optional browser dashboard and console interface.
- `refresh_report.py`: refresh figures and reviewed explanations from existing predictions, without retraining or changing metrics.
- `tests/test_core.py`: preprocessing, class probabilities, exact explanations, vocabulary isolation, serialization, input handling, HTML escaping and completed-run checks.
- `report/`: graphical submission and machine-readable measured results, ready to include in a PR.
- `artifacts/full/`: ignored local model, test predictions and intermediate outputs.
- `artifacts/quick/`: separate ignored smoke-run outputs; never overwrites the full model/report.
- `data/`, `.runtime/`, `.cache/`, `.venv/`: ignored local-only files.

Dataset-file SHA-256 values, Python/scikit-learn versions, timestamp, split sizes, selected settings and measured metrics are recorded in `report/metrics.json`. The model is stored as joblib locally; load only the model generated by this project. The submitted report remains readable without the model; on a fresh checkout, train once before using predictions.

Source dataset: Stanford Large Movie Review Dataset, official `stanfordnlp/imdb` train/test splits distributed on Hugging Face. No unsupervised reviews or outside sentiment labels are used.
