"""Step 3: train the Isolation Forest ONCE on baseline data and save it. Run: python model.py"""
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from preprocess import preprocess, risk_score

MODEL_PATH = "models/iso_bundle.joblib"
FEATURES = ["hour", "off_hours", "weekend", "is_perm_change", "public_flag", "pab_removed", "sens_w",
            "external", "no_mfa", "contractor", "actor_rarity"]


def _matrix(df, freq):
    d = df.copy()
    worst = -np.log(min(freq.values()))
    d["actor_rarity"] = d["actor"].map(lambda a: -np.log(freq[a]) if a in freq else worst + 1)
    return d[FEATURES]


def train(clean, path=MODEL_PATH):
    freq = clean["actor"].value_counts(normalize=True).to_dict()
    X = _matrix(clean, freq)
    scaler = StandardScaler().fit(X)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(scaler.transform(X))
    train_scores = np.sort(-iso.score_samples(scaler.transform(X)))
    joblib.dump({"iso": iso, "scaler": scaler, "freq": freq, "train_scores": train_scores}, path)
    return path


def load(path=MODEL_PATH):
    return joblib.load(path)


def score(clean, bundle, sensitivity=0.03):
    """Score new data with the saved model. sensitivity = share of baseline events treated as anomalous."""
    X = bundle["scaler"].transform(_matrix(clean, bundle["freq"]))
    out = clean.copy()
    out["anomaly_score"] = -bundle["iso"].score_samples(X)
    thr = np.quantile(bundle["train_scores"], 1 - sensitivity)
    out["anomaly"] = (out["anomaly_score"] >= thr).astype(int)
    return out


def analyse(raw, bundle, sensitivity=0.03):
    clean, quality = preprocess(raw)
    return score(risk_score(clean), bundle, sensitivity), quality


if __name__ == "__main__":
    raw = pd.read_csv("data/raw_audit_events_noisy.csv")
    clean, q = preprocess(raw)
    print("Cleaning report:", q)
    train(clean); print("Model saved to", MODEL_PATH)
    res = score(risk_score(clean), load())
    hi = res.tier.isin(["High", "Critical"]); an = res.anomaly == 1
    for name, flag in [("Rule score >= High", hi), ("Isolation Forest 3%", an), ("Both agree", hi & an)]:
        print(f"{name:22s} flagged={int(flag.sum()):4d} precision={res.loc[flag,'is_anomaly'].mean():.2f} "
              f"recall={res.loc[flag,'is_anomaly'].sum()/res.is_anomaly.sum():.2f}")
