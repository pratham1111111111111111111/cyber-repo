# Cloud Storage Permission Misconfiguration Review

Pipeline: noisy data -> preprocessing -> anomaly model (trained once, saved) -> Streamlit dashboard with CSV upload.

## Run
```
pip install -r requirements.txt
python generate_data.py     # creates noisy baseline + a sample file to upload (data/)
python model.py             # preprocesses baseline, trains Isolation Forest, saves models/iso_bundle.joblib
streamlit run app.py        # upload any CSV with the required columns
```
Required CSV columns: timestamp, actor, action, bucket, sensitivity, principal, src_ip_type, mfa (event_id optional).

## Files
- generate_data.py  simulated noisy audit logs (duplicates, mixed dates, case issues, missing values, injected risky events)
- preprocess.py     cleaning, feature extraction, explainable risk score with reasons
- model.py          train once and save; score new data with the saved model
- app.py            Streamlit dashboard (data quality, risk overview, anomalies, recommendations, downloads)
- test_app.py       headless smoke test
