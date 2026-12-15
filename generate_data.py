"""Step 1: generate simulated, NOISY cloud-storage audit logs."""
import numpy as np, pandas as pd

ACTORS = [f"user{i:02d}" for i in range(1, 21)] + ["svc-backup", "svc-ci", "admin-root", "contractor-ext"]
BUCKETS = [("hr-records", "Confidential"), ("finance-reports", "Confidential"), ("customer-pii", "Restricted"),
           ("marketing-assets", "Public"), ("app-logs", "Internal"), ("dev-artifacts", "Internal"),
           ("backups", "Restricted"), ("shared-docs", "Internal")]
ACTIONS = ["PutBucketAcl", "PutObjectAcl", "PutBucketPolicy", "DeleteBucketPolicy", "GetObject", "ListBucket",
           "PutPublicAccessBlock", "DeletePublicAccessBlock"]
P_ACT = [.08, .07, .06, .02, .40, .25, .06, .06]


def make(n=3000, seed=42, n_public=60, n_pab=25, start="2026-10-01"):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        b = BUCKETS[rng.integers(len(BUCKETS))]
        hr = int(np.clip(rng.normal(13, 3.5), 0, 23)) if rng.random() > .08 else int(rng.integers(0, 6))
        rows.append(dict(event_id=i,
            timestamp=pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(0, 60)), hours=hr, minutes=int(rng.integers(0, 60))),
            actor=ACTORS[rng.integers(len(ACTORS))], action=rng.choice(ACTIONS, p=P_ACT), bucket=b[0], sensitivity=b[1],
            principal=rng.choice(["internal-group", "specific-user", "AllUsers", "AllAuthenticatedUsers"], p=[.55, .35, .06, .04]),
            src_ip_type=rng.choice(["corp", "vpn", "external"], p=[.7, .2, .1]), mfa=rng.choice([1, 0], p=[.85, .15])))
    df = pd.DataFrame(rows)
    # injected misconfigurations (ground truth, kept separately)
    perm = df.index[df.action.isin(["PutBucketAcl", "PutObjectAcl", "PutBucketPolicy"])]
    a = rng.choice(perm, n_public, replace=False); df.loc[a, "principal"] = "AllUsers"
    b = rng.choice(df.index, n_pab, replace=False)
    df.loc[b, ["actor", "action", "src_ip_type", "mfa"]] = ["contractor-ext", "DeletePublicAccessBlock", "external", 0]
    df.loc[b, "timestamp"] = df.loc[b, "timestamp"].dt.normalize() + pd.Timedelta(hours=3)
    df["is_anomaly"] = df.index.isin(list(a) + list(b)).astype(int)   # ground truth for evaluation only
    # noise
    raw = df.copy(); raw["timestamp"] = raw["timestamp"].astype(object); m = len(raw)
    k = rng.choice(m, int(m * .05), replace=False); raw.loc[k, "actor"] = raw.loc[k, "actor"].str.upper() + " "
    k = rng.choice(m, int(m * .04), replace=False); raw.loc[k, "action"] = raw.loc[k, "action"].str.lower()
    for c, f in [("principal", .047), ("sensitivity", .03), ("src_ip_type", .027)]:
        raw.loc[rng.choice(m, int(m * f), replace=False), c] = np.nan
    k = rng.choice(m, int(m * .023), replace=False)
    raw.loc[k, "timestamp"] = df.loc[k, "timestamp"].dt.strftime("%d/%m/%Y %H:%M")
    raw = pd.concat([raw, raw.sample(int(m * .04), random_state=1)]).sample(frac=1, random_state=2).reset_index(drop=True)
    return raw, None


if __name__ == "__main__":
    raw, _ = make()
    raw.to_csv("data/raw_audit_events_noisy.csv", index=False)
    new, _ = make(n=800, seed=7, n_public=20, n_pab=8, start="2026-12-01")   # a "new" file to test upload
    new["event_id"] += 100000
    new.to_csv("data/sample_upload.csv", index=False)
    print("raw:", len(raw), "rows; sample_upload:", len(new), "rows")
