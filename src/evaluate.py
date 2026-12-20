"""Eğitilmiş modeli test seti üzerinde değerlendirir.

Kullanım:
    python src/evaluate.py            -> metrikler + rapor dosyaları
    python src/evaluate.py --errors 10 -> yanlış sınıflandırılan 10 örnek
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import load_dataset, PROCESSED_DIR
from model import MODEL_PATH, ARTIFACTS_DIR, LABEL_NAMES

REPORTS_DIR = ARTIFACTS_DIR / "reports"


def evaluate(n_errors: int = 0):
    processed = PROCESSED_DIR / "news.csv"
    df = pd.read_csv(processed) if processed.exists() else load_dataset()

    # model.py ile aynı bölme (random_state=42) -> birebir aynı test seti
    X = df["text"].astype(str)
    y = df["label"].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    bundle = joblib.load(MODEL_PATH)
    vectorizer, model = bundle["vectorizer"], bundle["model"]
    y_pred = model.predict(vectorizer.transform(X_test))

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)

    print(f"Test örneği sayısı : {len(y_test)}")
    print(f"Accuracy            : {acc:.4f}")
    print(f"Precision (sahte)   : {prec:.4f}")
    print(f"Recall    (sahte)   : {rec:.4f}")
    print(f"F1        (sahte)   : {f1:.4f}")
    print("\nSınıflandırma raporu:")
    print(classification_report(y_test, y_pred, target_names=["Gerçek", "Dezenformasyon"]))
    print("Karışıklık matrisi:")
    print(confusion_matrix(y_test, y_pred))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    import json
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "test_size": int(len(y_test)),
        "accuracy": round(float(acc), 4),
        "precision_fake": round(float(prec), 4),
        "recall_fake": round(float(rec), 4),
        "f1_fake": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    cm_df = pd.DataFrame(cm, index=["gercek", "sahte"], columns=["tahmin_gercek", "tahmin_sahte"])
    cm_df.to_csv(REPORTS_DIR / "confusion_matrix.csv")
    ConfusionMatrixDisplay(cm, display_labels=["Gerçek", "Dezenformasyon"]).plot()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close()
    print(f"\nRaporlar: {REPORTS_DIR}/")

    if n_errors:
        results = pd.DataFrame({"text": X_test.values, "y_true": y_test.values, "y_pred": y_pred})
        errors = results[results["y_true"] != results["y_pred"]]
        print(f"\nYanlış sınıflandırılan {len(errors)} örnekden ilk {n_errors} tanesi:")
        for _, r in errors.head(n_errors).iterrows():
            print(f"\n[gerçek={LABEL_NAMES[int(r.y_true)]} -> tahmin={LABEL_NAMES[int(r.y_pred)]}]")
            print(str(r.text)[:300])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--errors", type=int, default=0, help="gösterilecek hata örneği sayısı")
    args = parser.parse_args()
    evaluate(n_errors=args.errors)


if __name__ == "__main__":
    main()
