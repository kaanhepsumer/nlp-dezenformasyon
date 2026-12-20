# Sistem Mimarisi ve SDLC

## 1. Genel Mimari

Proje **modüler monolit** mimarisindedir: tek Python süreci içinde frontend ve backend birleşiktir (Streamlit modeli). Harici servis, API sunucusu veya ayrı veritabanı sunucusu yoktur.

```mermaid
flowchart TB
    subgraph Kullanici["Kullanıcı"]
        Tarayici["Tarayıcı (Web)"]
    end

    subgraph Uygulama["Uygulama Süreci (tek process)"]
        subgraph Frontend["Frontend — Streamlit"]
            UI["ui.py<br/>sayfalar, formlar, grafikler"]
        end
        subgraph Backend["Backend — Python"]
            MODEL["model.py<br/>predict / explain / train / log"]
            LOADER["data_loader.py<br/>veri yükleme + normalizasyon"]
            EVAL["evaluate.py<br/>metrik + rapor"]
        end
    end

    subgraph Depolama["Depolama (dosya tabanlı)"]
        RAW["data/raw/*.csv<br/>ham veri setleri"]
        PROC["data/processed/news.csv"]
        ART["artifacts/<br/>model.joblib<br/>predictions.csv<br/>feedback.csv<br/>reports/"]
    end

    Tarayici -->|HTTP| UI
    UI -->|fonksiyon çağrısı| MODEL
    MODEL --> LOADER
    MODEL --> ART
    LOADER --> RAW
    LOADER --> PROC
    EVAL --> ART
```

## 2. Katman Analizi

| Katman | Bileşen | Dosya | Görev |
|---|---|---|---|
| **Frontend** | Streamlit UI | `src/ui.py` | Haber girişi, sonuç gösterimi, grafikler, geri bildirim |
| **Backend (iş mantığı)** | ML pipeline | `src/model.py` | TF-IDF vektörleme, LogisticRegression tahmin/açıklama/eğitim |
| **Backend (veri)** | Data loader | `src/data_loader.py` | 3 kaynağı `text,label` şemasına normalize eder |
| **Backend (değerlendirme)** | Evaluator | `src/evaluate.py` | Test metrikleri, confusion matrix, rapor üretimi |
| **Veritabanı** | Dosya depolama | `data/`, `artifacts/` | CSV + joblib (ilişki tabanlı DB yerine) |

## 3. Kullanılan Teknoloji ve Araçlar

| Amaç | Teknoloji | Not |
|---|---|---|
| Dil | Python 3.11 | Tek dil, uçtan uca |
| UI framework | Streamlit 1.68 | Frontend+backend birleşik |
| Veri işleme | pandas | CSV/Excel okuma, DataFrame |
| ML kütüphanesi | scikit-learn 1.9 | TF-IDF, LogisticRegression, metrikler |
| Vektörleştirme | TfidfVectorizer | 1-2 gram, max 50k özellik |
| Sınıflandırıcı | LogisticRegression | `class_weight="balanced"` |
| Model serileştirme | joblib | `artifacts/model.joblib` |
| Görselleştirme | matplotlib, seaborn | Confusion matrix PNG |
| Versiyon kontrol | git | (opsiyonel) |

## 4. "Veritabanı" Katmanı

İlişkisel DB kullanılmamıştır; yerine **dosya tabanlı kalıcılık** vardır:

| Dosya | İçerik | Kim yazar |
|---|---|---|
| `data/raw/turkish_fake_news.csv` | HF Türkçe set (5326 satır) | Manuel indirme |
| `data/raw/islenmis_fake.csv` | 88 sahte haber | Manuel |
| `data/raw/islenmis_gercek.csv` | 5223 gerçek haber | Manuel |
| `data/processed/news.csv` | Birleşik 10.637 haber (`text,label`) | `data_loader.py` |
| `artifacts/model.joblib` | Eğitilmiş vectorizer+model | `model.py` |
| `artifacts/predictions.csv` | Kullanıcı tahmin logları | `ui.py` → `log_prediction()` |
| `artifacts/feedback.csv` | Geri bildirimler | `ui.py` → `log_feedback()` |
| `artifacts/reports/metrics.json` | Test metrikleri | `evaluate.py` |
| `artifacts/reports/confusion_matrix.png` | Matris grafiği | `evaluate.py` |

> Gerçek üretim sisteminde `predictions.csv`/`feedback.csv` → PostgreSQL/SQLite, `model.joblib` → model registry'ye taşınır.

## 5. SDLC Aşamaları

```mermaid
flowchart LR
    A["1. Gereksinim<br/>(fake/real sınıflandırma,<br/>Streamlit UI, ≥%90 hedef)"] --> B["2. Tasarım<br/>(katmanlar, veri şeması,<br/>model seçimi)"]
    B --> C["3. Geliştirme<br/>(data_loader → model →<br/>evaluate → ui)"]
    C --> D["4. Test<br/>(train/test split, accuracy,<br/>confusion matrix, hata analizi)"]
    D --> E["5. Dağıtım<br/>(streamlit run, artifacts/)"]
    E --> F["6. Bakım<br/>(yeni veri, geri bildirim<br/>csv'leri, metrik takibi)"]
    F -.->|geri bildirim| C
```

| Aşama | Bu projede yapılan |
|---|---|
| Gereksinim | Türkçe haber için real/fake sınıflandırıcı + web arayüzü |
| Tasarım | TF-IDF+LR baseline; veri 3 kaynaktan normalize; Streamlit UI |
| Geliştirme | `data_loader.py` → `model.py` → `evaluate.py` → `ui.py` sırasıyla |
| Test | %20 stratified test split; accuracy %96; F1 %93; 84 hata incelendi |
| Dağıtım | `streamlit run src/ui.py` tek komutla ayağa kalkar |
| Bakım | `predictions.csv`/`feedback.csv` ile kullanıcı davranışı izlenir |

## 6. Çalışma Akışı (Runtime)

```mermaid
sequenceDiagram
    actor U as Kullanıcı
    participant UI as ui.py (Streamlit)
    participant M as model.py
    participant V as model.joblib
    participant D as predictions.csv

    U->>UI: Haber metni girer + "Sınıflandır"
    UI->>M: predict(title + body)
    M->>V: vectorizer.transform → predict_proba
    V-->>M: (label, olasılık)
    M-->>UI: sonuç
    UI->>D: log_prediction()
    UI-->>U: Karar + olasılık çubuğu + kelime çipleri
    U->>UI: Geri bildirim (👍/👎)
    UI->>D: log_feedback()
```
