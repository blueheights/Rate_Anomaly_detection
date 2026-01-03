import pandas as pd

from rate_anomaly_detection.constant import method_detail, anomalies_found


def summarize_anomalies(df):
    methods = [col for col in df.columns if col.startswith("anomaly_")]
    summary = pd.DataFrame({
        method_detail: methods,
        anomalies_found: [df[m].sum() for m in methods]
    })
    return summary.sort_values(anomalies_found, ascending=False)
