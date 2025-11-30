# app_streamlit.py — McD Sentiment Dashboard (interaktif)
# Jalankan dgn: streamlit run app_streamlit.py
import os
import json
import time
import uuid
import requests
import pandas as pd
import numpy as np
import streamlit as st

# ===================== CONFIG & UTILS =====================
DEFAULT_API = "http://localhost:8080"
API_URL = os.getenv("API_URL", DEFAULT_API)

st.set_page_config(
    page_title="McD Sentiment Dashboard",
    page_icon="🍟",
    layout="wide",
)

@st.cache_data(show_spinner=False)
def _health_check(api_url: str):
    try:
        r = requests.get(f"{api_url}/health", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"status": "down", "error": str(e)}

def call_predict(api_url: str, texts):
    payload = {"inputs": [{"text": t} for t in texts]}
    r = requests.post(f"{api_url}/predict", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()

def to_confidence(probs: dict | None) -> float | None:
    if not probs:
        return None
    try:
        return float(max(probs.values()))
    except Exception:
        return None

def color_badge(label: str):
    # badge HTML sederhana (neg merah, pos hijau)
    color = "#10b981" if label == "pos" else ("#ef4444" if label == "neg" else "#64748b")
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:999px;font-size:12px">{label}</span>'

def pretty_prob(p: float | None):
    return "" if p is None else f"{p:.3f}"

def interleave_to_per_input(lines, results):
    """Mengelompokkan hasil flat menjadi per input.
       Asumsi: hasil dikirim berurutan per model (interleave) — kita kelompokkan per blok jumlah model unik.
    """
    if not results:
        return []
    models = sorted(list(set([r.get("model") for r in results if r.get("model")])))
    k = len(models) if models else 0
    blocks = [results[i:i+k] for i in range(0, len(results), k)]
    per_input = []
    for idx, block in enumerate(blocks):
        votes = {"neg": 0, "pos": 0}
        rows = []
        for r in block:
            model = r.get("model") or "-"
            pred = r.get("pred_label") or "-"
            probs = r.get("probs")
            cfd = to_confidence(probs)
            if pred in votes:
                votes[pred] += 1
            rows.append({
                "Model": model,
                "Prediksi": pred,
                "p(neg)": probs.get("neg") if probs else None,
                "p(pos)": probs.get("pos") if probs else None,
                "Confidence": cfd
            })
        # majority vote
        if votes["neg"] > votes["pos"]:
            mv_label = "neg"; support = votes["neg"]
        elif votes["pos"] > votes["neg"]:
            mv_label = "pos"; support = votes["pos"]
        else:
            mv_label = "tie"; support = votes["neg"]
        per_input.append({
            "index": idx,
            "text": lines[idx] if idx < len(lines) else "",
            "rows": rows,
            "majority": {"label": mv_label, "support": support, "total": k}
        })
    return per_input

def df_style(df: pd.DataFrame):
    # style sederhana: highlight prediksi & formatting p()
    fmt_cols = {}
    for c in ["p(neg)", "p(pos)", "Confidence"]:
        if c in df.columns:
            fmt_cols[c] = "{:.3f}"
    return df.style.format(fmt_cols)

# ===================== SIDEBAR =====================
with st.sidebar:
    st.header("⚙️ Pengaturan")
    api_url = st.text_input("API URL", value=API_URL)
    colA, colB = st.columns(2)
    if colA.button("Cek /health"):
        with st.spinner("Mengecek API..."):
            info = _health_check(api_url)
        if info.get("status") in ("ok", "UP"):
            st.success(info)
        else:
            st.error(info)
    save_csv = st.checkbox("Simpan hasil sebagai CSV", value=False)
    st.caption("Catatan: batasi CORS saat produksi.")

# ===================== HEADER =====================
col1, col2 = st.columns([0.72, 0.28])
with col1:
    st.title("🍟 McD Sentiment — Dashboard")
    st.write("Masukkan ulasan, jalankan prediksi, dan bandingkan output **SVM**, **LogReg**, dan **Naive Bayes** secara interaktif.")
with col2:
    info = _health_check(api_url)
    status = info.get("status")
    if status == "ok":
        st.metric("API", "Online", delta=f"sklearn {info.get('sklearn_version','?')}")
        st.caption(f"Model: {', '.join(info.get('models_loaded', [])) or '-'}")
    else:
        st.metric("API", "Offline", delta="cek URL")
        if "error" in info:
            st.caption(info["error"])

# ===================== TABS =====================
tab_predict, tab_batch, tab_history = st.tabs(["🔮 Prediksi", "📄 Batch (CSV)", "🕘 Riwayat"])

# ---------- TAB PREDIKSI ----------
with tab_predict:
    st.subheader("Input Ulasan")
    sample = "aplikasinya sering error pas bayar\npelayanannya ramah dan cepat"
    text = st.text_area("Ketik 1 baris = 1 ulasan", height=160, value=sample)
    colx, coly, colz = st.columns([0.4, 0.3, 0.3])
    with colx:
        group_view = st.checkbox("Kelompokkan per input", value=True)
    with coly:
        show_conf = st.checkbox("Tampilkan confidence", value=True)
    with colz:
        show_bars = st.checkbox("Bar probabilitas", value=True)

    if st.button("🚀 Prediksi"):
        lines = [s.strip() for s in text.split("\n") if s.strip()]
        if not lines:
            st.warning("Masukkan minimal satu ulasan.")
            st.stop()
        t0 = time.time()
        try:
            with st.spinner("Memanggil API /predict..."):
                resp = call_predict(api_url, lines)
        except Exception as e:
            st.error(f"Gagal memanggil API: {e}")
            st.stop()
        dt = time.time() - t0

        st.success(f"Sukses dalam {dt:.2f}s")
        # Coba deteksi bentuk respons
        results = resp.get("results")
        per_input = resp.get("per_input")

        if per_input:  # sudah grouped dari API
            for item in per_input:
                st.markdown("---")
                c1, c2 = st.columns([0.08, 0.92])
                with c1:
                    st.markdown(f"**#{item['input_index']+1}**")
                with c2:
                    st.write(item["input_text"])
                rows = []
                for m in item["models"]:
                    row = {"Model": m["model"], "Prediksi": m.get("pred_label")}
                    probs = m.get("probs")
                    if probs:
                        row["p(neg)"] = probs.get("neg")
                        row["p(pos)"] = probs.get("pos")
                        if show_conf:
                            row["Confidence"] = max(probs.values())
                    rows.append(row)
                df = pd.DataFrame(rows)
                st.dataframe(df_style(df), use_container_width=True)

                mv = item.get("majority_vote", {})
                badge = color_badge(mv.get("label","-"))
                st.markdown(f"**Majority vote**: {badge}  "
                            f"(*{mv.get('support','?')}/{mv.get('total_models','?')} model setuju*)",
                            unsafe_allow_html=True)
                if show_bars and "p(neg)" in df.columns and "p(pos)" in df.columns:
                    # bar kecil per model
                    for _, r in df.iterrows():
                        st.progress(int(100 * (r["p(pos)"] if not pd.isna(r["p(pos)"]) else 0.0)),
                                    text=f"{r['Model']} — p(pos) {pretty_prob(r['p(pos)'])}")
        else:
            # respons flat -> kita kelompokkan per input
            if not results:
                st.info("Tidak ada hasil (results kosong).")
            else:
                grouped = interleave_to_per_input(lines, results)
                for gi in grouped:
                    st.markdown("---")
                    c1, c2 = st.columns([0.08, 0.92])
                    with c1:
                        st.markdown(f"**#{gi['index']+1}**")
                    with c2:
                        st.write(gi["text"])

                    df = pd.DataFrame(gi["rows"])
                    st.dataframe(df_style(df), use_container_width=True)

                    mv = gi["majority"]
                    badge = color_badge(mv["label"])
                    st.markdown(f"**Majority vote**: {badge}  "
                                f"(*{mv['support']}/{mv['total']} model setuju*)",
                                unsafe_allow_html=True)
                    if show_bars and "p(neg)" in df.columns and "p(pos)" in df.columns:
                        for _, r in df.iterrows():
                            st.progress(int(100 * (r["p(pos)"] if not pd.isna(r["p(pos)"]) else 0.0)),
                                        text=f"{r['Model']} — p(pos) {pretty_prob(r['p(pos)'])}")

        # simpan riwayat session
        st.session_state.setdefault("history", [])
        stamp = {"id": str(uuid.uuid4())[:8], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "api": api_url, "inputs": lines, "response": resp}
        st.session_state["history"].insert(0, stamp)

        # Download JSON/CSV
        colD1, colD2 = st.columns(2)
        with colD1:
            st.download_button(
                "⬇️ Unduh hasil (JSON)",
                data=json.dumps(resp, ensure_ascii=False, indent=2),
                file_name="predict_results.json",
                mime="application/json",
            )
        with colD2:
            if save_csv:
                # Flatten ke CSV
                if results:
                    # dari flat
                    df_all = pd.DataFrame(results)
                elif per_input:
                    rows = []
                    for item in per_input:
                        for m in item["models"]:
                            row = {
                                "input_index": item["input_index"],
                                "input_text": item["input_text"],
                                "model": m["model"],
                                "pred_label": m.get("pred_label"),
                            }
                            probs = m.get("probs") or {}
                            row["p(neg)"] = probs.get("neg")
                            row["p(pos)"] = probs.get("pos")
                            rows.append(row)
                    df_all = pd.DataFrame(rows)
                else:
                    df_all = pd.DataFrame()
                if not df_all.empty:
                    st.download_button(
                        "⬇️ Unduh hasil (CSV)",
                        data=df_all.to_csv(index=False).encode("utf-8"),
                        file_name="predict_results.csv",
                        mime="text/csv",
                    )

# ---------- TAB BATCH (CSV) ----------
with tab_batch:
    st.subheader("Batch Prediksi via CSV")
    st.caption("Format: satu kolom bernama **text** berisi ulasan. Baris header wajib.")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
            st.stop()
        if "text" not in df.columns:
            st.error("CSV harus punya kolom 'text'.")
            st.stop()

        st.write("Contoh 5 baris pertama:")
        st.dataframe(df.head(5), use_container_width=True)

        if st.button("🚀 Jalankan Batch"):
            texts = df["text"].astype(str).fillna("").tolist()
            try:
                with st.spinner("Memanggil API /predict..."):
                    resp = call_predict(api_url, texts)
            except Exception as e:
                st.error(f"Gagal memanggil API: {e}")
                st.stop()

            results = resp.get("results")
            per_input = resp.get("per_input")
            if results:
                out = pd.DataFrame(results)
            elif per_input:
                rows = []
                for item in per_input:
                    for m in item["models"]:
                        row = {
                            "input_index": item["input_index"],
                            "input_text": item["input_text"],
                            "model": m["model"],
                            "pred_label": m.get("pred_label"),
                        }
                        probs = m.get("probs") or {}
                        row["p(neg)"] = probs.get("neg")
                        row["p(pos)"] = probs.get("pos")
                        rows.append(row)
                out = pd.DataFrame(rows)
            else:
                out = pd.DataFrame()

            if out.empty:
                st.info("Tidak ada hasil.")
            else:
                st.success(f"Berhasil: {len(out)} baris hasil.")
                st.dataframe(out, use_container_width=True)
                st.download_button(
                    "⬇️ Unduh hasil (CSV)",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="batch_predict_results.csv",
                    mime="text/csv",
                )

# ---------- TAB HISTORY ----------
with tab_history:
    st.subheader("Riwayat Prediksi (session ini)")
    hist = st.session_state.get("history", [])
    if not hist:
        st.info("Belum ada riwayat.")
    else:
        for h in hist:
            with st.expander(f"[{h['time']}] {len(h['inputs'])} input • API: {h['api']}"):
                st.write("**Inputs:**")
                st.code("\n".join(h["inputs"]))
                st.write("**Response:**")
                st.json(h["response"])
