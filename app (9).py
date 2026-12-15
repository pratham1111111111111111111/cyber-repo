"""Step 4: Streamlit dashboard. Run: streamlit run app.py"""
import os
import altair as alt
import pandas as pd
import streamlit as st
from model import MODEL_PATH, load, analyse, train
from preprocess import preprocess, risk_score

# create baseline data if the data folder was not uploaded to GitHub
if not (os.path.exists("data/raw_audit_events_noisy.csv") and os.path.exists("data/sample_upload.csv")):
    from generate_data import make
    os.makedirs("data", exist_ok=True)
    _raw, _ = make(); _raw.to_csv("data/raw_audit_events_noisy.csv", index=False)
    _new, _ = make(n=800, seed=7, n_public=20, n_pab=8, start="2026-12-01"); _new["event_id"] += 100000
    _new.to_csv("data/sample_upload.csv", index=False)

st.set_page_config(page_title="Cloud Storage Permission Risk", layout="wide")
TIER_COLORS = alt.Scale(domain=["Low", "Medium", "High", "Critical"], range=["#9fb3c4", "#e0a526", "#e06a2c", "#c3262e"])


@st.cache_resource
def get_bundle():
    if not os.path.exists(MODEL_PATH):  # first run: train once from baseline data, then reuse
        os.makedirs("models", exist_ok=True)
        clean, _ = preprocess(pd.read_csv("data/raw_audit_events_noisy.csv"))
        train(clean)
    return load()


@st.cache_data(show_spinner="Cleaning and scoring...")
def run(file_bytes_or_path, sensitivity):
    raw = pd.read_csv(file_bytes_or_path)
    return analyse(raw, get_bundle(), sensitivity)


st.title("Cloud Storage Permission Misconfiguration Review")
st.caption("Upload an audit-event CSV. It is cleaned, risk-scored and checked by an Isolation Forest trained once on baseline data.")

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Audit events (CSV)", type="csv")
    st.caption("Required columns: timestamp, actor, action, bucket, sensitivity, principal, src_ip_type, mfa")
    st.header("Settings")
    thr = st.slider("Alert threshold (risk score)", 25, 90, 50, 5)
    sens = st.slider("Anomaly sensitivity (%)", 1, 10, 3) / 100

src = up if up is not None else "data/sample_upload.csv"
if up is None:
    st.info("No file uploaded, showing the bundled sample file (data/sample_upload.csv).")
try:
    df, q = run(src, sens)
except ValueError as e:
    st.error(str(e)); st.stop()
except Exception as e:
    st.error(f"Could not read this file: {e}"); st.stop()
if df.empty:
    st.warning("No valid rows after cleaning."); st.stop()

df["alert"] = df["risk"] >= thr
alerts = df[df.alert].sort_values("risk", ascending=False)
both = df[df.alert & (df.anomaly == 1)]
sens_public = df[(df.public_flag == 1) & (df.is_perm_change == 1) & (df.sens_w >= 2)]

c = st.columns(5)
c[0].metric("Events analysed", f"{len(df):,}")
c[1].metric("Alerts (score >= threshold)", len(alerts))
c[2].metric("Critical", int((df.tier == "Critical").sum()))
c[3].metric("Anomalies (model)", int(df.anomaly.sum()))
c[4].metric("Public grants on sensitive data", len(sens_public))

t1, t2, t3, t4 = st.tabs(["Data quality", "Risk overview", "Anomalies", "Recommendations"])

with t1:
    a, b = st.columns(2)
    a.subheader("What was cleaned")
    a.dataframe(pd.DataFrame({"check": ["Rows in", "Rows out", "Duplicates removed", "Mixed date formats parsed",
                                        "Action names fixed", "Unparseable timestamps dropped"],
                              "count": [q["rows_in"], q["rows_out"], q["duplicates_removed"], q["mixed_date_formats"],
                                        q["action_names_fixed"], q["bad_timestamps_dropped"]]}), hide_index=True)
    b.subheader("Missing values before cleaning")
    b.dataframe(pd.Series(q["missing_before"], name="missing").rename_axis("column").reset_index(), hide_index=True)
    st.caption("Missing principal, sensitivity and source are labelled 'unknown' or 'Unlabeled' instead of guessed. Unlabeled buckets are scored like Confidential.")

with t2:
    a, b = st.columns(2)
    t = df.tier.value_counts().reindex(["Low", "Medium", "High", "Critical"]).fillna(0).rename_axis("tier").reset_index(name="events")
    a.subheader("Events by risk tier")
    a.altair_chart(alt.Chart(t).mark_bar().encode(x=alt.X("tier", sort=None), y="events", color=alt.Color("tier", scale=TIER_COLORS, legend=None)))
    h = df[df.is_perm_change == 1].groupby("hour").size().reindex(range(24), fill_value=0).rename("changes").reset_index()
    b.subheader("Permission changes by hour")
    b.altair_chart(alt.Chart(h).mark_bar().encode(x="hour:O", y="changes"))
    d = df[df.alert].groupby(df.timestamp.dt.date).size().rename("alerts").reset_index().rename(columns={"timestamp": "date"})
    st.subheader("Alerts per day")
    st.altair_chart(alt.Chart(d).mark_line(point=True).encode(x="date:T", y="alerts:Q"))
    a, b, c3 = st.columns(3)
    for col, key, title in [(a, "bucket", "Buckets with most alerts"), (b, "actor", "Actors with most alerts"), (c3, "action", "Risky actions")]:
        col.subheader(title)
        col.bar_chart(alerts[key].value_counts().head(8))

with t3:
    st.subheader("Rule score vs. anomaly model")
    st.write(f"**{len(both)}** events were flagged by both the rule score and the model. Review these first.")
    cols = ["timestamp", "actor", "action", "bucket", "sensitivity", "principal", "src_ip_type", "risk", "tier", "anomaly_score", "reasons"]
    view = st.radio("Show", ["Both agree", "Rule alerts only", "Model anomalies only"], horizontal=True)
    sel = {"Both agree": both, "Rule alerts only": df[df.alert & (df.anomaly == 0)],
           "Model anomalies only": df[(~df.alert) & (df.anomaly == 1)]}[view]
    st.dataframe(sel.sort_values("risk", ascending=False)[cols], hide_index=True)

with t4:
    st.subheader("Findings and recommended actions")
    pab = int(df.pab_removed.sum()); top_b = alerts.bucket.value_counts()
    recs = []
    if len(sens_public):
        recs.append(f"**Remove public access now:** {len(sens_public)} permission changes granted AllUsers or AllAuthenticatedUsers on Confidential, Restricted or unlabeled buckets.")
    if pab:
        recs.append(f"**Lock the public access block:** it was removed {pab} times. Allow this only for a small break-glass role.")
    if len(top_b):
        recs.append(f"**Start the least-privilege review with `{top_b.index[0]}`** ({top_b.iloc[0]} alerts), then the next buckets in the chart.")
    if len(alerts) and alerts.actor.value_counts().iloc[0] >= 5:
        a0 = alerts.actor.value_counts()
        recs.append(f"**Review account `{a0.index[0]}`:** {a0.iloc[0]} alerts. Scope it to the minimum buckets, require MFA, add expiry.")
    nm = int(((df.is_perm_change == 1) & (df.no_mfa == 1)).sum()); off = int(((df.is_perm_change == 1) & (df.off_hours == 1)).sum())
    recs.append(f"**Require MFA for permission changes:** {nm} changes had no MFA. {off} permission changes happened off-hours.")
    for r in recs:
        st.markdown("- " + r)
    st.subheader("Suggested alert logic")
    st.table(pd.DataFrame({"Severity": ["Page now", "Same-day ticket", "Weekly digest"],
        "Rule": ["Score >= 75, or rule alert AND model anomaly", "Score 50 to 74, or any off-hours, external or no-MFA permission change", "Medium score, or model anomaly the rules missed"],
        "Events in this file": [int(((df.risk >= 75) | (df.alert & (df.anomaly == 1))).sum()),
                                int(df.risk.between(50, 74).sum()),
                                int(((df.risk.between(25, 49)) | ((df.anomaly == 1) & (df.risk < 50))).sum())]}))
    st.caption("Limitations: weights are expert judgement; the model is trained on simulated baseline data and has no per-actor history; results show method, not a real environment.")

st.divider()
d1, d2 = st.columns(2)
d1.download_button("Download cleaned and scored data", df.drop(columns=["alert"]).to_csv(index=False), "scored_events.csv", "text/csv")
d2.download_button("Download alerts only", alerts.to_csv(index=False), "alerts.csv", "text/csv")
