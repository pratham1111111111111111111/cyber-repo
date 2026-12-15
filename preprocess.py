"""Step 2: preprocessing + feature extraction + explainable risk score."""
import numpy as np, pandas as pd

REQUIRED = ["timestamp", "actor", "action", "bucket", "sensitivity", "principal", "src_ip_type", "mfa"]
CANON_ACTIONS = ["PutBucketAcl", "PutObjectAcl", "PutBucketPolicy", "DeleteBucketPolicy", "GetObject", "ListBucket",
                 "PutPublicAccessBlock", "DeletePublicAccessBlock"]
PERM_ACTIONS = ["PutBucketAcl", "PutObjectAcl", "PutBucketPolicy", "DeleteBucketPolicy",
                "PutPublicAccessBlock", "DeletePublicAccessBlock"]
SENS_W = {"Restricted": 3, "Confidential": 2, "Internal": 1, "Public": 0, "Unlabeled": 2}
PUBLIC_PRINCIPALS = ["AllUsers", "AllAuthenticatedUsers"]


def _parse_time(s):
    s = s.astype(str).str.strip()
    t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    for fmt in ["%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"]:
        t = t.fillna(pd.to_datetime(s, format=fmt, errors="coerce"))
    return t


def preprocess(raw):
    """Return (clean_df, quality_report). Raises ValueError if required columns are missing."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}. Expected: {', '.join(REQUIRED)}")
    if "event_id" not in df.columns:
        df["event_id"] = range(len(df))
    q = {"rows_in": len(df), "missing_before": df[REQUIRED].isna().sum().to_dict()}
    # text normalisation
    df["actor"] = df["actor"].astype(str).str.strip().str.lower()
    amap = {a.lower(): a for a in CANON_ACTIONS}
    act = df["action"].astype(str).str.strip().str.lower()
    q["action_names_fixed"] = int((df["action"].astype(str).str.strip() != act.map(amap)).sum())
    df["action"] = act.map(amap).fillna("Other")
    df["bucket"] = df["bucket"].astype(str).str.strip().str.lower()
    sens = df["sensitivity"].astype(str).str.strip().str.title()
    df["sensitivity"] = sens.where(sens.isin(SENS_W), "Unlabeled")
    df["principal"] = df["principal"].fillna("unknown").astype(str).str.strip()
    df["src_ip_type"] = df["src_ip_type"].fillna("unknown").astype(str).str.strip().str.lower()
    df["mfa"] = pd.to_numeric(df["mfa"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    # timestamps
    raw_ts = df["timestamp"].astype(str)
    df["timestamp"] = _parse_time(df["timestamp"])
    q["mixed_date_formats"] = int((df["timestamp"].notna() & ~raw_ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")).sum())
    q["bad_timestamps_dropped"] = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    # duplicates
    n0 = len(df); df = df.drop_duplicates().reset_index(drop=True)
    q["duplicates_removed"] = n0 - len(df)
    q["rows_out"] = len(df)
    # features
    h = df["timestamp"].dt.hour
    df["hour"] = h
    df["off_hours"] = ((h < 6) | (h >= 22)).astype(int)
    df["weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
    df["is_perm_change"] = df["action"].isin(PERM_ACTIONS).astype(int)
    df["public_flag"] = df["principal"].isin(PUBLIC_PRINCIPALS).astype(int)
    df["pab_removed"] = (df["action"] == "DeletePublicAccessBlock").astype(int)
    df["sens_w"] = df["sensitivity"].map(SENS_W)
    df["external"] = (df["src_ip_type"] == "external").astype(int)
    df["no_mfa"] = 1 - df["mfa"]
    df["contractor"] = df["actor"].str.startswith("contractor").astype(int)
    return df, q


def risk_score(df):
    """Additive, explainable risk score (0-100) with the reasons behind it."""
    c = pd.DataFrame({
        "permission change": df.is_perm_change * 15,
        "public principal granted": df.public_flag * df.is_perm_change * 30,
        "public access block removed": df.pab_removed * 20,
        "sensitive bucket": df.sens_w * df.is_perm_change * 6,
        "public access to sensitive data": df.sens_w * df.public_flag * 4,
        "off-hours": df.off_hours * 10,
        "external source": df.external * 8,
        "no MFA on change": df.no_mfa * df.is_perm_change * 8,
        "contractor account": df.contractor * 10,
        "weekend": df.weekend * 3})
    out = df.copy()
    out["risk"] = c.sum(axis=1).clip(0, 100)
    out["tier"] = pd.cut(out["risk"], [-1, 24, 49, 74, 101], labels=["Low", "Medium", "High", "Critical"])
    mask = c.gt(0).to_numpy()
    out["reasons"] = [", ".join(c.columns[m]) for m in mask]
    return out
