import os
import traceback
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from joblib import load
from sklearn.pipeline import Pipeline

from app.schemas import PredictRequest, PredictResponse, PredictResponseRow
from app.utils import clean_text

# ================================
# 1) APP
# ================================
app = FastAPI(title="mcd-sentiment-api", version="1.0.0")

# CORS: saat production, batasi allow_origins ke domain dashboard-mu
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================
# 2) LOAD MODELS
# ================================
MODELS: Dict[str, Pipeline] = {}


def load_models() -> None:
    """Muat model dari app/models. Terima .joblib atau *_final.pkl.
    Juga dukung bundle all_models_bin.pkl (dict kunci svm/lr/nb)."""
    mdir = os.getenv("MODEL_DIR", "app/models")

    def load_candidate(path: str):
        try:
            obj = load(path)
            print(f"[CANDIDATE] {path} -> {type(obj)}")
            return obj
        except Exception as e:
            print(f"[ERR] failed load {path}: {e}")
            return None

    # 2.1 Coba per-file (.joblib atau *_final.pkl)
    candidates = {
        "SVM (Linear)":            ["svm_bin_final.pkl"],
        "LogisticRegression":      ["logreg_bin_final.pkl"],
        "NaiveBayes (Complement)": ["nb_bin_final.pkl"],
    }

    for name, fns in candidates.items():
        chosen = None
        for fn in fns:
            p = os.path.join(mdir, fn)
            if os.path.exists(p):
                obj = load_candidate(p)
                if isinstance(obj, Pipeline):
                    MODELS[name] = obj
                    chosen = p
                    print(f"[OK] using {name} from {p}")
                    break
                else:
                    print(f"[WARN] {p} is NOT a sklearn Pipeline. Skipped.")
        if not chosen:
            print(f"[WARN] no valid Pipeline found for: {name}")

    # 2.2 Fallback: bundle dict all_models_bin.pkl
    if not MODELS:
        bundle = os.path.join(mdir, "all_models_bin.pkl")
        if os.path.exists(bundle):
            obj = load_candidate(bundle)
            if isinstance(obj, dict):
                keymap = {
                    "SVM (Linear)":            ["svm", "svm_bin", "svm_pipeline"],
                    "LogisticRegression":      ["lr", "logreg", "logreg_bin", "lr_pipeline"],
                    "NaiveBayes (Complement)": ["nb", "nb_bin", "nb_pipeline", "naive_bayes"],
                }
                for name, keys in keymap.items():
                    for k in keys:
                        mdl = obj.get(k)
                        if isinstance(mdl, Pipeline):
                            MODELS[name] = mdl
                            print(f"[OK] using {name} from bundle key '{k}'")
                            break
                    if name not in MODELS:
                        print(f"[WARN] bundle has no Pipeline for: {name}")
            else:
                print(f"[WARN] bundle file is not a dict: {type(obj)}")

    print(f"[SUMMARY] loaded models: {list(MODELS.keys())}")


# panggil loader saat startup modul
load_models()

# ================================
# 3) HELPERS
# ================================
def _predict_safe(pipe: Pipeline, texts: List[str]) -> Dict[str, Any]:
    """Kembalikan prediksi/probabilitas atau error (tanpa raise)."""
    out: Dict[str, Any] = {}
    try:
        preds = pipe.predict(texts)
        out["preds"] = [str(p) for p in preds]
        if hasattr(pipe, "predict_proba"):
            probas = pipe.predict_proba(texts)
            out["probs"] = [{"neg": float(p[0]), "pos": float(p[1])} for p in probas]
        else:
            out["probs"] = [None] * len(texts)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = "".join(traceback.format_exc()[-800:])  # tail trace
    return out


# ================================
# 4) ROUTES
# ================================
@app.get("/")
def root():
    return {"message": "McD Sentiment API. Cek /health, /docs, dan /selftest."}


@app.get("/health")
def health():
    import sklearn
    return {
        "status": "ok",
        "sklearn_version": sklearn.__version__,
        "models_loaded": list(MODELS.keys()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req or not getattr(req, "inputs", None):
        raise HTTPException(status_code=400, detail="Field 'inputs' tidak boleh kosong.")

    texts_raw = [it.text for it in req.inputs if isinstance(it.text, str) and it.text.strip()]
    if not texts_raw:
        raise HTTPException(status_code=400, detail="Semua item 'text' harus string & tidak kosong.")

    texts = [clean_text(t) for t in texts_raw]

    if not MODELS:
        raise HTTPException(status_code=503, detail="Model belum dimuat. Cek /health.")

    # gabungkan hasil semua model (atau error per-model)
    results: List[PredictResponseRow | Dict[str, Any]] = []
    for name, pipe in MODELS.items():
        r = _predict_safe(pipe, texts)
        if "error" in r:
            # tampilkan error per model (tidak 500)
            results.append({"model": name, "error": r["error"]})
            continue
        for i in range(len(texts)):
            results.append(PredictResponseRow(
                model=name,
                pred_label=r["preds"][i],
                probs=r["probs"][i],
            ))
    return {"results": results}


@app.get("/selftest")
def selftest():
    """Tes cepat 2 kalimat; mengembalikan prediksi/atau error per model."""
    sample = [
        clean_text("aplikasinya sering error pas bayar"),
        clean_text("pelayanannya ramah dan cepat"),
    ]
    report = {}
    for name, pipe in MODELS.items():
        report[name] = _predict_safe(pipe, sample)
    return {"sample": sample, "report": report}
