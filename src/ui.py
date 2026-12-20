import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import predict, explain, log_prediction, log_feedback, PRED_LOG_PATH, FEEDBACK_PATH

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
REPORTS_DIR = ROOT / "artifacts" / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CM_PNG = REPORTS_DIR / "confusion_matrix.png"
NEWS_CSV = ROOT / "data" / "processed" / "news.csv"

st.set_page_config(page_title="Dezenformasyon Tespiti", layout="wide")

if not MODEL_PATH.exists():
    st.error("Model henüz eğitilmedi. Lütfen yöneticinize başvurun.")
    st.stop()

# ---------------- Önbellekli yükleyiciler (hız) ----------------
@st.cache_data
def _metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def _label_counts() -> dict:
    if NEWS_CSV.exists():
        df = pd.read_csv(NEWS_CSV)
        c = df["label"].value_counts()
        return {"Gerçek": int(c.get(0, 0)), "Dezenformasyon": int(c.get(1, 0)), "toplam": len(df)}
    return {}


@st.cache_data
def _ornekler():
    """Formu doldurmak için sabit örnek haberler."""
    if not NEWS_CSV.exists():
        return "", ""
    df = pd.read_csv(NEWS_CSV)
    gercek = df[df.label == 0].iloc[100]["text"][:600]
    sahte = df[df.label == 1].iloc[50]["text"][:600]
    return gercek, sahte


@st.cache_data
def _tahmin_gecmisi() -> pd.DataFrame:
    if PRED_LOG_PATH.exists():
        return pd.read_csv(PRED_LOG_PATH)
    return pd.DataFrame()


@st.cache_data
def _geri_bildirimler() -> pd.DataFrame:
    if FEEDBACK_PATH.exists():
        return pd.read_csv(FEEDBACK_PATH)
    return pd.DataFrame()


def _kelime_cipleri(kelimeler, renk):
    """Kelime listesini renkli rozet (chip) HTML'ine çevirir."""
    return "".join(
        f'<span style="display:inline-block;background:{renk}14;color:{renk};'
        f'border:1px solid {renk}44;border-radius:999px;padding:4px 12px;'
        f'margin:3px 5px 3px 0;font-size:0.85rem;white-space:nowrap">{w}</span>'
        for w, _ in kelimeler
    )


metrics = _metrics()
counts = _label_counts()
ORNEK_GERCEK, ORNEK_SAHTE = _ornekler()

# ---------------- Mikro-etkileşimler ----------------
st.html(
    """
    <style>
      .st-key-siniflandir button {
        transition: transform .15s ease, box-shadow .15s ease;
      }
      .st-key-siniflandir button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(29, 78, 216, .28);
      }
      .st-key-giris-kart, .st-key-sonuc-kart {
        transition: border-color .2s ease, box-shadow .2s ease;
      }
      .st-key-giris-kart:hover, .st-key-sonuc-kart:hover {
        border-color: rgba(29, 78, 216, .55) !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, .06);
      }
      [class*="st-key-nav_"] button {
        transition: transform .15s ease, box-shadow .15s ease, background-color .15s ease;
        text-align: left;
      }
      [class*="st-key-nav_"] button:hover {
        transform: translateX(4px);
        box-shadow: 0 2px 8px rgba(15, 23, 42, .12);
      }
      /* Sidebar'ı makul genişlikte tut, içeriğe yer aç */
      section[data-testid="stSidebar"] {
        min-width: 280px !important;
        max-width: 320px !important;
      }
    </style>
    """
)

# ---------------- Başlık ----------------
st.html(
    """
    <div style="font-size:2rem;font-weight:800;letter-spacing:-0.02em;margin-bottom:0.15rem">
      Haber Dezenformasyon Tespiti
    </div>
    <div style="opacity:0.6;font-size:0.95rem;margin-bottom:1.5rem">
      Haber metninin gerçek mi dezenformasyon mu olduğunu tahmin eder
    </div>
    """
)

# ---------------- Sol menü ----------------
SAYFALAR = ["Haber Sınıflandır", "Model Metrikleri", "Karışıklık Matrisi", "Veri Dağılımı"]


def _sayfa_sec(ad):
    st.session_state["sayfa"] = ad


with st.sidebar:
    # Marka bloğu
    st.html(
        """
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
          <div style="width:36px;height:36px;border-radius:10px;flex-shrink:0;
                      background:linear-gradient(135deg,#1d4ed8,#60a5fa);
                      display:flex;align-items:center;justify-content:center;
                      color:#fff;font-weight:800;font-size:15px">D</div>
          <div>
            <div style="font-weight:700;font-size:0.92rem;line-height:1.2">Dezenformasyon<br>Tespiti</div>
            <div style="font-size:0.7rem;opacity:0.55">NLP haber sınıflandırıcı</div>
          </div>
        </div>
        """
    )

    with st.popover("☰ Menü", width="stretch"):
        aktif = st.session_state.get("sayfa", SAYFALAR[0])
        for i, ad in enumerate(SAYFALAR):
            st.button(
                ad,
                key=f"nav_{i}",
                type="primary" if ad == aktif else "secondary",
                width="stretch",
                on_click=_sayfa_sec,
                args=(ad,),
            )

    sayfa = st.session_state.get("sayfa", SAYFALAR[0])
    st.markdown(f"**Sayfa:** {sayfa}")
    st.divider()

    # Canlı istatistikler
    tahminler = _tahmin_gecmisi()
    tahmin_sayisi = len(tahminler)
    bugun = int((pd.to_datetime(tahminler["ts"], errors="coerce").dt.date == pd.Timestamp.now().date()).sum()) if tahmin_sayisi else 0

    st.markdown("**Model**")
    if metrics:
        st.caption(f"Test accuracy: %{metrics['accuracy'] * 100:.1f}")
    st.markdown("**Kullanım**")
    st.caption(f"{tahmin_sayisi} tahmin · bugün {bugun}")

    # Sorgulanan haberlerin geçmişi — tıklayınca forma geri yükler
    if tahmin_sayisi:
        st.markdown("**Geçmiş**")
        def _gecmisten_yukle(metin):
            st.session_state["f_metin"] = metin
            st.session_state["sayfa"] = "Haber Sınıflandır"

        for i, (_, r) in enumerate(tahminler.tail(5).iloc[::-1].iterrows()):
            etiket = "Sahte" if int(r["label"]) == 1 else "Gerçek"
            kisa = str(r["text"]).replace("\n", " ")[:55]
            st.button(
                f"{etiket} · %{float(r['prob']) * 100:.0f} — {kisa}…",
                on_click=_gecmisten_yukle,
                args=(str(r["text"]),),
                key=f"hist_{i}",
                width="stretch",
            )

    st.divider()
    st.caption("TF-IDF + Logistic Regression")
    st.caption("v1.0 · 10.637 haber")

# ---------------- Haber Sınıflandır ----------------
if sayfa == "Haber Sınıflandır":
    # Giriş kartı — tam genişlik
    with st.container(border=True, key="giris-kart"):
        st.subheader("Haber girin")
        haber_baslik = st.text_input("Başlık", key="f_baslik", placeholder="Haberin başlığı")
        haber_metin = st.text_area(
            "Metin",
            key="f_metin",
            height=220,
            placeholder="Haberin gövdesini buraya yapıştırın...",
        )

        def _ornek_yukle(metin):
            st.session_state["f_baslik"] = ""
            st.session_state["f_metin"] = metin

        b1, b2, b3 = st.columns([1, 1, 2], gap="medium")
        with b1:
            st.button("Örnek: gerçek haber", on_click=_ornek_yukle, args=(ORNEK_GERCEK,), width="stretch")
        with b2:
            st.button("Örnek: sahte haber", on_click=_ornek_yukle, args=(ORNEK_SAHTE,), width="stretch")
        with b3:
            gonder = st.button("Sınıflandır", type="primary", width="stretch", key="siniflandir")

    # Sonuç kartı — tam genişlik
    st.write("")
    with st.container(border=True, key="sonuc-kart"):
        st.subheader("Sonuç")
        if "sonuc" not in st.session_state:
            st.info("Bir haber girip **Sınıflandır** butonuna basın — veya örnek butonlarını deneyin.")
        else:
            s = st.session_state["sonuc"]
            fake_prob = s["fake_prob"]

            col_verdict, col_bar = st.columns([1, 3], gap="large", vertical_alignment="center")
            with col_verdict:
                if s["label"] == 1:
                    st.error("### Dezenformasyon")
                else:
                    st.success("### Gerçek")
            with col_bar:
                # Tek parça olasılık çubuğu
                st.html(
                    f"""
                    <div>
                      <div style="display:flex;height:36px;border-radius:8px;overflow:hidden">
                        <div style="width:{fake_prob * 100:.1f}%;background:#dc2626"></div>
                        <div style="width:{(1 - fake_prob) * 100:.1f}%;background:#16a34a"></div>
                      </div>
                      <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:0.85rem">
                        <span style="color:#dc2626;font-weight:600">Sahte %{fake_prob * 100:.1f}</span>
                        <span style="color:#16a34a;font-weight:600">Gerçek %{(1 - fake_prob) * 100:.1f}</span>
                      </div>
                    </div>
                    """
                )

            if fake_prob > 0.8:
                st.caption("Model bu haberi büyük olasılıkla dezenformasyon olarak değerlendiriyor.")
            elif fake_prob < 0.2:
                st.caption("Model bu haberi büyük olasılıkla gerçek olarak değerlendiriyor.")
            else:
                st.caption("Karar belirsiz — model iki sınıf arasında kararsız.")

            st.divider()

            # Geri bildirim — her tahminde yeni key
            fb_key = f"fb_{st.session_state.get('fb_n', 0)}"
            st.markdown("**Bu sonuç doğru muydu?**")
            fb = st.feedback(options="faces", key=fb_key)
            fb_logged = st.session_state.get("fb_logged")
            if fb is not None and fb != fb_logged:
                log_feedback(fb, s["icerik"])
                st.session_state["fb_logged"] = fb
                _geri_bildirimler.clear()
                st.toast("Geri bildiriminiz kaydedildi", icon=":material/feedback:")

            with st.expander("Model neye baktı?"):
                fake_words, real_words = explain(s["icerik"])
                st.markdown("**Sahte yönünde**")
                st.markdown(_kelime_cipleri(fake_words, "#dc2626"), unsafe_allow_html=True)
                st.write("")
                st.markdown("**Gerçek yönünde**")
                st.markdown(_kelime_cipleri(real_words, "#16a34a"), unsafe_allow_html=True)
                st.caption("TF-IDF × model katsayısı — kararın en güçlü kelime kanıtları.")

            # Son tahminler
            gecmis = st.session_state.get("gecmis", [])
            if gecmis:
                st.divider()
                st.markdown("**Son tahminler**")
                for g in gecmis[-3:][::-1]:
                    etiket = "Sahte" if g["label"] == 1 else "Gerçek"
                    st.caption(f"{etiket} · %{g['prob'] * 100:.0f} — {g['text'][:70]}…")

    # Alt sıra: bento bilgi kartları
    st.write("")
    acc_text = f"%{metrics['accuracy'] * 100:.1f}" if metrics else "—"
    info = [
        ("Model", "TF-IDF +<br>Logistic Regression"),
        ("Test accuracy", acc_text),
        ("Veri seti", f"{counts.get('toplam', 0):,} haber<br>(3 kaynak)" if counts else "—"),
    ]
    cols = st.columns(3, gap="large", border=True)
    for col, (baslik, deger) in zip(cols, info):
        with col:
            st.markdown(f"**{baslik}**")
            st.markdown(deger, unsafe_allow_html=True)

    if gonder:
        icerik = f"{haber_baslik} {haber_metin}".strip()
        if len(icerik) < 40:
            st.warning("Metin çok kısa. Daha anlamlı bir tahmin için başlık + gövde girin.")
            st.session_state.pop("sonuc", None)
        else:
            with st.spinner("Analiz ediliyor..."):
                label, fake_prob = predict(icerik)
            log_prediction(icerik, label, fake_prob)
            _tahmin_gecmisi.clear()
            st.session_state["sonuc"] = {"label": label, "fake_prob": fake_prob, "icerik": icerik}
            st.session_state["fb_n"] = st.session_state.get("fb_n", 0) + 1
            st.session_state["fb_logged"] = None
            st.session_state.setdefault("gecmis", []).append(
                {"label": label, "prob": fake_prob, "text": icerik[:100]}
            )
            st.toast("Sınıflandırma tamamlandı", icon=":material/check_circle:")
            st.rerun()

if sayfa == "Model Metrikleri":
    st.header("Model Metrikleri")

    if metrics:
        m1, m2 = st.columns(2, gap="large")
        m1.metric("Accuracy", f"%{metrics['accuracy'] * 100:.1f}")
        m2.metric("Precision", f"%{metrics['precision_fake'] * 100:.1f}", help="Sahte sınıfı için")
        m3, m4 = st.columns(2, gap="large")
        m3.metric("Recall", f"%{metrics['recall_fake'] * 100:.1f}", help="Sahte sınıfı için")
        m4.metric("F1", f"%{metrics['f1_fake'] * 100:.1f}", help="Sahte sınıfı için")
        st.caption(f"Test seti: {metrics['test_size']} örnek")
    else:
        st.info("Performans raporu henüz oluşturulmadı.")

    # Kullanıcı etkileşim analitiği
    st.subheader("Kullanıcı Etkileşimi")
    tahminler = _tahmin_gecmisi()
    if not tahminler.empty:
        u1, u2 = st.columns(2, gap="large")
        with u1:
            with st.container(border=True):
                st.markdown(f"**Toplam tahmin:** {len(tahminler)}")
                dagilim = tahminler["label"].value_counts()
                st.bar_chart({"Gerçek": int(dagilim.get(0, 0)), "Sahte": int(dagilim.get(1, 0))})
        with u2:
            with st.container(border=True):
                geri = _geri_bildirimler()
                if geri.empty:
                    st.caption("Henüz geri bildirim yok.")
                else:
                    st.markdown(f"**Geri bildirim sayısı:** {len(geri)}")
                    st.caption(str(geri["value"].value_counts().to_dict()))
                st.markdown("**Son tahminler**")
                st.dataframe(
                    tahminler[["ts", "label", "prob"]].tail(10).iloc[::-1],
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.info("Henüz kullanıcı tahmini kaydedilmedi. 'Haber Sınıflandır' sayfasından birkaç tahmin yapın.")

elif sayfa == "Karışıklık Matrisi":
    st.header("Karışıklık Matrisi")
    if CM_PNG.exists():
        st.image(str(CM_PNG), width="stretch", alt="Modelin karışıklık matrisi grafiği")
    else:
        st.info("Karışıklık matrisi henüz oluşturulmadı.")

elif sayfa == "Veri Dağılımı":
    st.header("Veri Dağılımı")
    if counts:
        st.bar_chart({"Gerçek": counts["Gerçek"], "Dezenformasyon": counts["Dezenformasyon"]})
        st.caption(f"Toplam {counts['toplam']:,} haber")
    else:
        st.info("Veri seti henüz işlenmedi.")

st.divider()
st.caption("Model yalnızca dil kalıplarına bakar; gerçek doğrulama yapmaz.")
