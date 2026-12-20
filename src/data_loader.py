"""Veri setlerini yükler ve tek bir şemaya normalize eder.

Çıktı şeması: text (başlık + gövde), label (1 = dezenformasyon/sahte, 0 = gerçek)

Kaynaklar (data/raw/ altı):
- turkish_fake_news.csv : HuggingFace isakulaksiz/turkish-fake-news-detection
                          (title, description, status: 0=sahte, 1=gerçek)
- islenmis_fake.csv     : kullanıcının sahte haberleri (title, text)
- islenmis_gercek.csv   : kullanıcının gerçek haberleri (title, _text)
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

FAKE_LABEL = 1
REAL_LABEL = 0


def _clean_text(title, body) -> str:
    """Başlık ve gövdeyi birleştirip temel temizliği yapar."""
    title = "" if pd.isna(title) else str(title)
    body = "" if pd.isna(body) else str(body)
    text = f"{title} {body}".strip()
    # kontrol karakterleri ve fazla boşlukları temizle
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _frame(records) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=["text", "label"])
    df = df[df["text"].str.len() >= 40]  # çok kısa/bozuk satırları at
    df = df.drop_duplicates(subset="text")
    return df.reset_index(drop=True)


def load_hf_dataset(path: Path) -> pd.DataFrame:
    """HuggingFace Türkçe seti: status 0 -> sahte, 1 -> gerçek."""
    df = pd.read_csv(path)
    records = [
        (_clean_text(r.title, r.description), FAKE_LABEL if r.status == 0 else REAL_LABEL)
        for r in df.itertuples()
    ]
    return _frame(records)


def load_islenmis_fake(path: Path) -> pd.DataFrame:
    """Kullanıcının sahte haber seti."""
    df = pd.read_csv(path)
    body_col = "text" if "text" in df.columns else df.columns[1]
    records = [
        (_clean_text(t, b), FAKE_LABEL)
        for t, b in zip(df["title"], df[body_col])
    ]
    return _frame(records)


def load_islenmis_gercek(path: Path) -> pd.DataFrame:
    """Kullanıcının gerçek haber seti (xlsx'ten csv'ye çevrilmiş hali)."""
    df = pd.read_csv(path)
    body_col = "_text" if "_text" in df.columns else "text"
    records = [
        (_clean_text(t, b), REAL_LABEL)
        for t, b in zip(df["title"], df[body_col])
    ]
    return _frame(records)


def load_dataset(data_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Tüm kaynakları birleştirip etiket dağılımını yazdırır."""
    parts = [
        load_hf_dataset(data_dir / "turkish_fake_news.csv"),
        load_islenmis_fake(data_dir / "islenmis_fake.csv"),
        load_islenmis_gercek(data_dir / "islenmis_gercek.csv"),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)

    counts = df["label"].value_counts().sort_index()
    print(f"Toplam: {len(df)} haber")
    print(f"  Gerçek (0): {counts.get(REAL_LABEL, 0)}")
    print(f"  Dezenformasyon (1): {counts.get(FAKE_LABEL, 0)}")
    return df


def save_processed(df: pd.DataFrame, out_dir: Path = PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "news.csv"
    df.to_csv(path, index=False)
    print(f"Kaydedildi: {path}")
    return path
