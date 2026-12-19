"""Sparse, explainable sentiment models. No sentiment dictionaries or test leakage."""
import html
import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def clean_text(text):
    # Strip actual HTML before unescaping: encoded literal text remains text.
    text = re.sub(r"<[^>]*>", " ", str(text))
    return re.sub(r"\s+", " ", html.unescape(text)).strip().lower()


class NBLogistic(ClassifierMixin, BaseEstimator):
    """NB log-count ratios rescale TF-IDF features before logistic regression."""
    def __init__(self, C=4.0, alpha=1.0, max_iter=1000):
        self.C = C
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Training requires both labels: 0 and 1.")
        positive = np.asarray(X[y == 1].sum(axis=0)).ravel() + self.alpha
        negative = np.asarray(X[y == 0].sum(axis=0)).ravel() + self.alpha
        self.ratio_ = np.log((positive / positive.sum()) / (negative / negative.sum()))
        self.model_ = LogisticRegression(C=self.C, solver="liblinear", max_iter=self.max_iter, random_state=42)
        self.model_.fit(X.multiply(self.ratio_), y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X.multiply(self.ratio_))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @property
    def coef_(self):
        return self.model_.coef_ * self.ratio_

    @property
    def intercept_(self):
        return self.model_.intercept_


EXPERIMENTS = [
    dict(name="01 · Baseline", grams=(1, 1), features=20000, min_df=2, stop=None, model="lr"),
    dict(name="02 · Bigrams", grams=(1, 2), features=20000, min_df=2, stop=None, model="lr"),
    dict(name="03 · Larger vocabulary", grams=(1, 2), features=100000, min_df=2, stop=None, model="lr"),
    dict(name="04 · English stopwords", grams=(1, 2), features=100000, min_df=2, stop="english", model="lr"),
    dict(name="05 · Naive Bayes", grams=(1, 2), features=100000, min_df=2, stop=None, model="nb"),
    dict(name="06 · NB-weighted logistic", grams=(1, 2), features=100000, min_df=2, stop=None, model="nblr"),
    dict(name="07 · Rare terms + trigrams", grams=(1, 3), features=200000, min_df=3, stop=None, model="nblr"),
]


def build_pipeline(spec):
    vectorizer = TfidfVectorizer(preprocessor=clean_text, lowercase=False,
        ngram_range=tuple(spec["grams"]), max_features=spec["features"],
        min_df=spec["min_df"], stop_words=spec["stop"], sublinear_tf=True,
        strip_accents="unicode", dtype=np.float64)
    classifier = {"lr": lambda: LogisticRegression(C=4, solver="liblinear", max_iter=1000, random_state=42),
                  "nb": lambda: MultinomialNB(alpha=0.5), "nblr": NBLogistic}[spec["model"]]()
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def feature_weights(pipeline):
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, MultinomialNB):
        return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    return classifier.coef_[0]


def explain(pipeline, text, limit=15):
    """Exact additive contributions to the positive-class log odds."""
    vectorizer = pipeline.named_steps["tfidf"]
    row = vectorizer.transform([text]).tocsr()
    names = vectorizer.get_feature_names_out()
    weights = feature_weights(pipeline)
    contributions = [(str(names[i]), float(value * weights[i]))
                     for i, value in zip(row.indices, row.data)]
    return sorted(contributions, key=lambda pair: abs(pair[1]), reverse=True)[:limit]


def predict_review(pipeline, text):
    if not isinstance(text, str) or not clean_text(text):
        raise ValueError("Please enter a non-empty English movie review.")
    if len(text) > 100000:
        raise ValueError("Please keep the review below 100,000 characters.")
    vector = pipeline.named_steps["tfidf"].transform([text])
    if vector.nnz == 0:
        raise ValueError("No known words found. Try a longer English movie review.")
    probability = float(pipeline.predict_proba([text])[0, 1])
    return dict(label=int(probability >= 0.5), probability=probability,
                confidence=max(probability, 1 - probability), features=explain(pipeline, text))
