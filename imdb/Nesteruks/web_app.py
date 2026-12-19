"""Optional browser dashboard: python run.py web. The default app is native."""
from pathlib import Path
import json

# VS Code's Run Python File executes this directly; start Streamlit for that case.
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        import sys
        from streamlit.web import cli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()),
                    "--server.headless", "true", "--browser.gatherUsageStats", "false"]
        raise SystemExit(cli.main())

import joblib
import pandas as pd
import streamlit as st
from core import predict_review
from reports import highlighted

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/full"
st.set_page_config(page_title="Nesteruks · Sentiment lab", page_icon="◈", layout="wide")
st.markdown('''<style>
.stApp{background:#f6f7fb;color:#20283d} .block-container{max-width:1250px;padding-top:3rem}
h1{letter-spacing:-.055em!important;font-size:3.8rem!important;line-height:1.04!important}
h2,h3{letter-spacing:-.025em} [data-testid="stMetric"]{background:white;border:1px solid #e0e4ef;border-radius:14px;padding:20px}
.kicker{color:#5368d4;letter-spacing:.18em;font-size:12px;font-weight:800;margin-bottom:20px}
.subtitle{color:#637087;font-size:19px;max-width:760px;margin:20px 0 32px}
.xray{background:white;border:1px solid #e0e4ef;padding:24px;border-radius:14px;line-height:2;font-size:17px}
mark{color:inherit;border-radius:3px;padding:2px 0}button{border-radius:8px!important}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="kicker">NESTERUKS / IMDB / APPLIED MACHINE LEARNING</div>', unsafe_allow_html=True)
st.title("Reading between the reviews.")
st.markdown('<p class="subtitle">A movie review. A prediction. The words behind the decision.<br>Explore a measured, explainable sentiment classifier.</p>', unsafe_allow_html=True)
if not (OUT / "metrics.json").exists() or not (OUT / "model.joblib").exists():
    st.info("Train the model first. The full pipeline generates the model, evaluation and graphical report.")
    st.code("python train.py", language="bash")
    st.stop()


@st.cache_resource
def load_model(stamp):
    return joblib.load(OUT / "model.joblib")


pipeline = load_model((OUT / "model.joblib").stat().st_mtime_ns)
summary = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
columns = st.columns(4)
for col, label, value in zip(columns, ["TEST ACCURACY", "TEST F1", "HELD-OUT REVIEWS", "EXPERIMENTS"],
    [f'{summary["test"]["accuracy"]:.2%}', f'{summary["test"]["f1"]:.4f}', f'{summary["test_size"]:,}', "7"]):
    col.metric(label, value)
st.caption(f'Selected model: {summary["selected"]["name"]} · Official IMDB split · Seed 42')
review_tab, experiments_tab, errors_tab, method_tab = st.tabs(["Review lab", "Experiments & charts", "Confident mistakes", "How it works"])

with review_tab:
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.subheader("What did you think?")
        with st.form("review"):
            text = st.text_area("Your English movie review", value="The performances were wonderful, and the story stayed with me long after the credits. A beautiful film worth watching.", height=200, max_chars=100000)
            submitted = st.form_submit_button("Analyze review", type="primary")
        st.caption("Runs locally. Reviews are not saved. This model predicts positive or negative; it has no neutral class.")
    with right:
        st.subheader("The model's reading")
        if submitted:
            try:
                result = predict_review(pipeline, text)
                st.metric("POSITIVE" if result["label"] else "NEGATIVE", f'{result["confidence"]:.1%}', help="Probability assigned to the predicted class")
                st.progress(result["probability"], text=f'P(positive) = {result["probability"]:.3f}')
                st.caption("Confidence is an uncalibrated estimate. Sarcasm, mixed opinions and unfamiliar writing can cause confident mistakes.")
                frame = pd.DataFrame(result["features"], columns=["Phrase", "Log-odds contribution"])
                st.dataframe(frame, hide_index=True, width="stretch")
            except ValueError as exc:
                st.warning(str(exc))
        else:
            st.info("Analyze a review to see the prediction and its strongest word and phrase contributions.")
    if submitted:
        try:
            predict_review(pipeline, text)
            st.subheader("Text X-ray")
            st.markdown('<div class="xray">' + highlighted(pipeline, text) + '</div>', unsafe_allow_html=True)
            st.caption("Green pushes positive; red pushes negative. Highlights show unigram contributions only. The table includes phrases and their exact additive contributions.")
        except ValueError:
            pass

with experiments_tab:
    st.subheader("Seven experiments. One fixed protocol.")
    st.write("Every experiment uses the same stratified 20,000 / 5,000 training–validation split. Validation F1 selects the winner, which is refit on all 25,000 training reviews. The official 25,000-review test set is evaluated afterward.")
    results = pd.DataFrame(json.loads((OUT / "experiments.json").read_text(encoding="utf-8")))
    st.dataframe(results[["name", "accuracy", "f1", "vocabulary", "seconds"]], hide_index=True, width="stretch")
    st.image(str(OUT / "experiments.png"))
    for title, image in [("What the model learned", "feature_importance"), ("Where it succeeds and fails", "confusion_matrix"),
                         ("How confident is it?", "confidence"), ("ROC & precision–recall", "curves"),
                         ("Does confidence match reality?", "calibration"), ("Does review length matter?", "review_length")]:
        with st.expander(title):
            st.image(str(OUT / f"{image}.png"))
    st.download_button("Download complete HTML report", (OUT / "report.html").read_bytes(), file_name="Nesteruks-IMDB-report.html", mime="text/html")

with errors_tab:
    st.subheader("Confident doesn't always mean correct.")
    st.write("The three incorrect test predictions with the highest predicted-class probability. Explanations are hypotheses to discuss during the project defense.")
    for error in json.loads((OUT / "errors.json").read_text(encoding="utf-8")):
        with st.container(border=True):
            st.markdown(f'**Test review #{error["index"]} · {error["confidence"]:.1%} confidence**')
            st.write(f'True label: {"positive" if error["actual"] else "negative"} · Predicted: {"positive" if error["predicted"] else "negative"}')
            st.write(error["analysis"])
            with st.expander("Read review & model evidence"):
                st.markdown('<div class="xray">' + highlighted(pipeline, error["text"]) + '</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(error["contributions"], columns=["Phrase", "Contribution"]), hide_index=True)

with method_tab:
    st.subheader("From words to a decision")
    st.markdown("""1. **Clean:** remove HTML, decode entities, collapse whitespace and lowercase. Preserve negations.
2. **Vectorize:** learn a vocabulary from training data only. TF-IDF gives rare, informative words more weight; sublinear term frequency reduces repetition effects.
3. **Learn:** compare logistic regression, multinomial Naive Bayes, and NB-weighted logistic regression. The latter rescales each feature by its training-class log-count ratio.
4. **Select:** compare validation F1. Refit the winner on all official training data.
5. **Evaluate:** report accuracy, F1, AUC, Brier score and diagnostic plots on the untouched official test set.

Each local contribution is **TF-IDF × effective coefficient**. The sum plus the intercept determines positive log odds. The model learns associations; it does not understand a film or reliably detect irony.

**Why these experiments?** Bigrams capture short negations such as “not good”; a larger vocabulary keeps less common phrases; stopword removal can lose sentiment-bearing negations. Naive Bayes offers a fast alternative; NB weighting combines class-specific frequency information with a discriminative classifier. Use the measured results to judge whether each change helped.

**Limitations:** English movie reviews only; no neutral class; no guarantee for short comments, other languages, sarcasm or reviews from different domains. Probabilities are not separately calibrated. Nothing is trained on the official test labels.
""")
    st.subheader("Five random training examples")
    for sample in json.loads((OUT / "training_samples.json").read_text(encoding="utf-8")):
        with st.expander(f'Training review #{sample["index"]} · label {sample["label"]}'):
            st.write(sample["raw"])
            st.caption("After preprocessing")
            st.write(sample["cleaned"])
st.divider()
st.caption("NESTERUKS · Stanford Large Movie Review Dataset · Local, reproducible, explainable.")
