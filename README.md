# NLP Dezenformasyon Tespiti

Haber metinlerini **gerçek** veya **dezenformasyon (sahte)** olarak sınıflandıran NLP projesi.

## Mimari (Layer'lar)

```mermaid
flowchart LR
    U["Kullanıcı (tarayıcı)"] --> FE["Frontend: ui.py<br/>(Streamlit)"]
    FE --> BE["Backend: model.py<br/>(TF-IDF + LR)"]
    BE --> DL["data_loader.py<br/>(veri katmanı)"]
    DL --> DB[("Depolama:<br/>data/ + artifacts/")]
```

| Katman | Dosya | Görev |
|---|---|---|
| Frontend | `src/ui.py` | Haber girişi, sonuç, grafikler, geri bildirim |
| Backend | `src/model.py` | Tahmin, açıklama, eğitim, loglama |
| Veri | `src/data_loader.py` | Kaynakları `text,label` şemasına normalize eder |
| Değerlendirme | `src/evaluate.py` | Test metrikleri + confusion matrix raporu |
| Veritabanı | `data/`, `artifacts/` | CSV dosyaları + `model.joblib` (DB yerine dosya tabanlı) |

Detaylı şema: [`docs/sistem_mimarisi.md`](docs/sistem_mimarisi.md)

## Model

- **Özellik çıkarma:** TF-IDF (1-2 gram, max 50.000 özellik)
- **Sınıflandırıcı:** Logistic Regression (`class_weight="balanced"` — sınıf dengesizliğini telafi eder)
- **Test accuracy:** ~0.96 (held-out test seti üzerinde)

## Veri Seti

`data/raw/` altında üç kaynak birleştirilir (`src/data_loader.py`):

| Dosya | Kaynak | Etiket |
|---|---|---|
| `turkish_fake_news.csv` | HuggingFace `isakulaksiz/turkish-fake-news-detection` (TRT + Teyit.org) | `status`: 0=sahte, 1=gerçek |
| `islenmis_fake.csv` | İşlenmiş sahte haberler | 1 (dezenformasyon) |
| `islenmis_gercek.csv` | İşlenmiş gerçek haberler | 0 (gerçek) |

Her satır `title + body` birleştirilerek `text` alanına yazılır. `label=1` → Dezenformasyon, `label=0` → Gerçek.

## Gereksinimler

- Python 3.10+
- pip

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# Modeli eğit (veriyi hazırlar, eğitir, artifacts/model.joblib kaydeder)
python src/model.py

# Değerlendirme raporu (metrikler + confusion matrix)
python src/evaluate.py

# Tek metinle test
python src/model.py --predict "Haber metni buraya"

# Web arayüzü
streamlit run src/ui.py
```

Tarayıcıda açılan sayfada haber metnini yapıştırıp **Sınıflandır** butonuna basın; sonuç, olasılık çubuğu ve modelin dayandığı kelimeler gösterilir.

## Proje Yapısı

```
src/
  data_loader.py   # veri setlerini yükler, tek şemaya normalize eder (text, label)
  model.py         # TF-IDF + LogisticRegression eğitimi, değerlendirme, tahmin, loglama
  evaluate.py      # test metrikleri + confusion matrix raporu
  ui.py            # Streamlit arayüzü (4 sayfa: sınıflandır, metrikler, matris, dağılım)
data/
  raw/             # ham veri setleri
  processed/       # normalize edilmiş news.csv
artifacts/
  model.joblib     # eğitilmiş vectorizer + model
  predictions.csv  # kullanıcı tahmin logları
  feedback.csv     # kullanıcı geri bildirimleri
  reports/         # metrikler + confusion matrix çıktıları
docs/
  sistem_mimarisi.md  # mimari + SDLC şeması
```

## Notlar

- Test accuracy yüksek görünse de model kısmen **kaynak/stil farklılıklarını** öğrenmiş olabilir
  (örn. TRT telgraf üslubu vs. Teyit.org iddia başlıkları). Gerçek dünya performansı daha düşük olabilir.
- Sahte haber sınıfı eğitimde azınlıkta; `class_weight="balanced"` ile dengelendi.
