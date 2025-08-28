
---

## `src/tagger.py`
```python
# src/tagger.py
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict

# Zero-shot via transformers (MNLI)
from transformers import pipeline

# Supervised (few-shot) via sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

DEFAULT_LABELS = ["bug", "billing", "feature_request", "how_to", "account", "performance"]

class ZeroShotTagger:
    def __init__(self, candidate_labels: List[str] = None, multi_label: bool = True):
        self.candidate_labels = candidate_labels or DEFAULT_LABELS
        self.multi_label = multi_label
        self.clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    def predict_topk(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        out = self.clf(text, self.candidate_labels, multi_label=True)
        labels = out["labels"]
        scores = out["scores"]
        pairs = list(zip(labels, scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:k]

class SupervisedTagger:
    """Simple few-shot fine-tuning: TF-IDF + Logistic Regression."""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
        self.model = LogisticRegression(max_iter=200)
        self.le = LabelEncoder()
        self._fitted = False

    def fit(self, texts: List[str], labels: List[str]):
        y = self.le.fit_transform(labels)
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, y)
        self._fitted = True

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        assert self._fitted, "Call fit() first."
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def predict_topk(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        prob = self.predict_proba([text])[0]
        idx = np.argsort(prob)[::-1][:k]
        labels = self.le.inverse_transform(idx)
        return [(labels[i], float(prob[idx_i])) for i, idx_i in enumerate(idx)]

    def evaluate(self, texts: List[str], labels: List[str]) -> str:
        X = self.vectorizer.transform(texts)
        y_true = self.le.transform(labels)
        y_pred = self.model.predict(X)
        return classification_report(y_true, y_pred, target_names=self.le.classes_)

def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        raise ValueError("CSV must contain a 'text' column.")
    return df

def demo_zero_shot(csv_path: str, candidate_labels: Optional[List[str]] = None, k: int = 3) -> pd.DataFrame:
    df = load_dataset(csv_path)
    z = ZeroShotTagger(candidate_labels)
    topk_list = df["text"].apply(lambda t: z.predict_topk(t, k))
    df["zs_topk"] = topk_list
    return df

def demo_supervised(csv_path: str, k: int = 3, test_size: float = 0.25, random_state: int = 42) -> Dict[str, object]:
    df = load_dataset(csv_path)
    if "optional_label" not in df.columns:
        raise ValueError("For supervised demo, CSV must have 'optional_label' column.")
    df = df.dropna(subset=["optional_label"])
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["optional_label"],
                                                        test_size=test_size, random_state=random_state, stratify=df["optional_label"])
    sup = SupervisedTagger()
    sup.fit(X_train.tolist(), y_train.tolist())
    report = sup.evaluate(X_test.tolist(), y_test.tolist())

    # add top-3 predictions for test set
    preds_topk = [sup.predict_topk(t, k=k) for t in X_test.tolist()]
    out_df = pd.DataFrame({"text": X_test.tolist(), "true": y_test.tolist(), "pred_topk": preds_topk})
    return {"report": report, "preds": out_df, "model": sup}
