"""TF-IDF + LogisticRegression ile dezenformasyon sınıflandırıcı.

Kullanım:
    python src/model.py            -> eğit, değerlendir, artifacts/model.joblib kaydet
    python src/model.py --predict "haber metni"   -> tek örnek tahmini
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import load_dataset, save_processed, FAKE_LABEL, REAL_LABEL

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
PRED_LOG_PATH = ARTIFACTS_DIR / "predictions.csv"
FEEDBACK_PATH = ARTIFACTS_DIR / "feedback.csv"

LABEL_NAMES = {REAL_LABEL: "Gerçek", FAKE_LABEL: "Dezenformasyon"}


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )


def build_model() -> LogisticRegression:
    # class_weight='balanced': sahte/gerçek dengesizliğini telafi eder
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)


def train_test_size() -> float:
    return 0.2


def train(df: pd.DataFrame | None = None):
    """Eğitimi çalıştırır, metrikleri yazdırır ve modeli diske kaydeder."""
    if df is None:
        df = load_dataset()
        save_processed(df)

    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=train_test_size(), stratify=y, random_state=42
    )
    print(f"Eğitim: {len(X_train)} | Test: {len(X_test)}")

    vectorizer = build_vectorizer()
    model = build_model()

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nSınıflandırma raporu:")
    print(classification_report(y_test, y_pred, target_names=["Gerçek", "Dezenformasyon"]))
    print("Karışıklık matrisi (satır=gerçek etiket, sütun=tahmin):")
    print(confusion_matrix(y_test, y_pred))

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model}, MODEL_PATH)
    print(f"\nModel kaydedildi: {MODEL_PATH}")
    return accuracy


_bundle = None


def _get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def load_model():
    """Kayıtlı modeli yükler (ui.py ve --predict bunu kullanır)."""
    bundle = _get_bundle()
    return bundle["vectorizer"], bundle["model"]


def predict(text: str) -> tuple[int, float]:
    """Metin için (label, olasılık) döner. Olasılık = P(dezenformasyon)."""
    vectorizer, model = load_model()
    vec = vectorizer.transform([text])
    proba = model.predict_proba(vec)[0]
    label = int(model.predict(vec)[0])
    fake_prob = float(proba[list(model.classes_).index(FAKE_LABEL)])
    return label, fake_prob


def explain(text: str, top_n: int = 8):
    """Tahmine en çok katkı veren kelimeleri döner.

    Dönen: (fake_leaning, real_leaning) — her biri (kelime, katkı) listesi.
    """
    vectorizer, model = load_model()
    vec = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    contrib = (vec.toarray()[0] * model.coef_[0])

    fake_words, real_words = [], []
    for i in np.argsort(-np.abs(contrib)):
        word, score = str(names[i]), float(contrib[i])
        if score > 0 and len(fake_words) < top_n:
            fake_words.append((word, score))
        elif score < 0 and len(real_words) < top_n:
            real_words.append((word, -score))
        if len(fake_words) >= top_n and len(real_words) >= top_n:
            break
    return fake_words, real_words


def log_prediction(text: str, label: int, prob: float):
    """Her kullanıcı tahminini artifacts/predictions.csv'ye ekler (analitik için)."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    row = pd.DataFrame([{
        "ts": pd.Timestamp.now().isoformat(timespec="seconds"),
        "label": int(label),
        "prob": round(float(prob), 4),
        "text": text[:500],
    }])
    row.to_csv(PRED_LOG_PATH, mode="a", header=not PRED_LOG_PATH.exists(), index=False)


def log_feedback(value, text: str):
    """Kullanıcı geri bildirimini artifacts/feedback.csv'ye ekler."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    row = pd.DataFrame([{
        "ts": pd.Timestamp.now().isoformat(timespec="seconds"),
        "value": str(value),
        "text": text[:300],
    }])
    row.to_csv(FEEDBACK_PATH, mode="a", header=not FEEDBACK_PATH.exists(), index=False)


def main():
    parser = argparse.ArgumentParser(description="Dezenformasyon sınıflandırıcı")
    parser.add_argument("--predict", type=str, default=None, help="Tahmin edilecek haber metni")
    args = parser.parse_args()

    if args.predict:
        label, prob = predict(args.predict)
        print(f"Sonuç: {LABEL_NAMES[label]} (dezenformasyon olasılığı: {prob:.2%})")
    else:
        train()


if __name__ == "__main__":
    main()
