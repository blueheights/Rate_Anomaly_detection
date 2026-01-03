import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_auc_score, \
    average_precision_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.cluster import KMeans
from sklearn.svm import OneClassSVM
from pyod.models.abod import ABOD
from pyod.models.knn import KNN
from prophet import Prophet
from keras.models import Sequential, Model
from keras.layers import Dense, LSTM, Input
from keras.optimizers import Adam
from scipy.stats import zscore
from rate_anomaly_detection.constant import date_field, rate_field, precision_label, recall_label, f1_score_label, \
    accuracy_label, roc_auc_label, pr_auc_label, confusion_matrix_label, z_anomaly, isolation_forest_anomaly, \
    local_outlier_factor_anomaly, robust_covariant_anomaly, k_means_detector_anomaly, abod_detector_anomaly, \
    knn_detector_anomaly, one_class_svm_anomaly, lstm_detector_anomaly


# === Metric Calculation ===
def evaluate(y_true, y_pred, y_score):
    return {
        precision_label: precision_score(y_true, y_pred, zero_division=0),
        recall_label: recall_score(y_true, y_pred, zero_division=0),
        f1_score_label: f1_score(y_true, y_pred, zero_division=0),
        accuracy_label: accuracy_score(y_true, y_pred),
        roc_auc_label: roc_auc_score(y_true, y_score),
        pr_auc_label: average_precision_score(y_true, y_score),
        confusion_matrix_label: confusion_matrix(y_true, y_pred).tolist()
    }


# === Model Detectors ===
def z_score_detector(df):
    scores = np.abs(zscore(df[rate_field]))
    pred = (scores > 3).astype(int)
    return pred, scores


def isolation_forest_detector(df):
    model = IsolationForest(contamination=0.1, random_state=42)
    pred = model.fit_predict(df[[rate_field]])
    score = -model.decision_function(df[[rate_field]])
    return (pred == -1).astype(int), score


def lof_detector(df):
    model = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
    pred = model.fit_predict(df[[rate_field]])
    score = -model.negative_outlier_factor_
    return (pred == -1).astype(int), score


def robust_cov_detector(df):
    model = EllipticEnvelope(contamination=0.1)
    model.fit(df[[rate_field]])
    pred = model.predict(df[[rate_field]])
    score = -model.decision_function(df[[rate_field]])
    return (pred == -1).astype(int), score


def kmeans_detector(df):
    model = KMeans(n_clusters=2, random_state=42)
    labels = model.fit_predict(df[[rate_field]])
    centers = model.cluster_centers_
    dists = np.linalg.norm(df[[rate_field]] - centers[labels], axis=1)
    threshold = np.percentile(dists, 90)
    return (dists > threshold).astype(int), dists


def abod_detector(df):
    model = ABOD(contamination=0.1)
    model.fit(df[[rate_field]])
    return model.labels_, model.decision_scores_


def knn_detector(df):
    model = KNN(contamination=0.1)
    model.fit(df[[rate_field]])
    return model.labels_, model.decision_scores_


def one_class_svm_detector(df):
    model = OneClassSVM(nu=0.1, kernel="rbf", gamma="auto")
    model.fit(df[[rate_field]])
    pred = model.predict(df[[rate_field]])
    score = -model.decision_function(df[[rate_field]])
    return (pred == -1).astype(int), score


def prophet_detector(df):
    prophet_df = df.rename(columns={date_field: 'ds', rate_field: 'y'})
    model = Prophet()
    model.fit(prophet_df[['ds', 'y']])
    forecast = model.predict(prophet_df[['ds']])
    errors = np.abs(forecast['yhat'] - prophet_df['y'])
    threshold = np.percentile(errors, 90)
    return (errors > threshold).astype(int).to_numpy(), errors.to_numpy()


def lstm_detector(df, lookback=10):
    df = df.copy()
    df.set_index(date_field, inplace=True)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[[rate_field]])

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i])
        y.append(scaled[i])
    X, y = np.array(X), np.array(y)

    model = Sequential([
        LSTM(50, activation='relu', input_shape=(lookback, 1)),
        Dense(1)
    ])
    model.compile(optimizer=Adam(), loss='mse')
    model.fit(X, y, epochs=10, verbose=0)

    y_pred = model.predict(X, verbose=0)
    errors = np.abs(y_pred.flatten() - y.flatten())
    threshold = np.percentile(errors, 90)
    labels = (errors > threshold).astype(int)

    full_labels = np.zeros(len(df))
    full_scores = np.zeros(len(df))
    full_labels[lookback:] = labels
    full_scores[lookback:] = errors
    return full_labels.astype(int), full_scores


# === Main Execution ===
def performance_metrics(df):
    models = {
        z_anomaly: z_score_detector,
        isolation_forest_anomaly: isolation_forest_detector,
        local_outlier_factor_anomaly: lof_detector,
        robust_covariant_anomaly: robust_cov_detector,  # comment out for useCase2 if needed
        k_means_detector_anomaly: kmeans_detector,
        abod_detector_anomaly: abod_detector,
        knn_detector_anomaly: knn_detector,
        one_class_svm_anomaly: one_class_svm_detector,
        # 'Prophet': prophet_detector,
        lstm_detector_anomaly: lstm_detector
    }

    metrics_list = []

    for name, func in models.items():
        print(f"\n--- {name} ---")
        if name != 'anomaly_rc':#comment out for useCase2 and remove tab till mark start
            synthetic_label = name
            y_true = df[synthetic_label].values

            try:
                y_pred, y_score = func(df)
                metrics = evaluate(y_true, y_pred, y_score)
                metrics["model"] = name
                metrics_list.append(metrics)
                for k, v in metrics.items():
                    if k != "model":
                        print(f"{k}: {v}")
            except Exception as e:
                print(f"Error in {name}: {e}")
        #mark end
    return metrics_list
