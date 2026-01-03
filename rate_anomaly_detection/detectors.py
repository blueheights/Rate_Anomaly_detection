import numpy as np
from keras.src.optimizers import Adam
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import OneClassSVM
from sklearn.linear_model import SGDOneClassSVM
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from pyod.models.abod import ABOD
from keras.models import Sequential, Model
from keras.layers import Dense, LSTM, Input

from rate_anomaly_detection.constant import z_score, rate_field, z_anomaly, rate_scaled, isolation_forest_anomaly, \
    local_outlier_factor_anomaly, robust_covariant_anomaly, one_class_svm_anomaly, sgd_one_class_svm_anomaly, \
    k_means_detector_anomaly, abod_detector_anomaly, knn_detector_anomaly, lstm_detector_anomaly, \
    auto_encoder_detector_anomaly, ensemble_detector, auto_encoder_detector_recon_error
from rate_anomaly_detection.utils import set_seed


def z_score_detector(df):
    df[z_score] = (df[rate_field] - df[rate_field].mean()) / df[rate_field].std()
    df[z_anomaly] = abs(df[z_score]) > 3
    return df


def isolation_forest_detector(df):
    iso = IsolationForest(contamination=0.05, random_state=42)
    df[isolation_forest_anomaly] = iso.fit_predict(df[[rate_scaled]]) == -1
    return df


def local_outlier_factor_detector(df):
    lof = LocalOutlierFactor(n_neighbors=20)
    df[local_outlier_factor_anomaly] = lof.fit_predict(df[[rate_scaled]].values) == -1
    return df


def robust_covariance_detector(df):
    rc = EllipticEnvelope(contamination=0.05)
    df[robust_covariant_anomaly] = rc.fit_predict(df[[rate_scaled]]) == -1
    return df


def one_class_svm_detector(df):
    ocsvm = OneClassSVM(nu=0.05, kernel="rbf")
    df[one_class_svm_anomaly] = ocsvm.fit_predict(df[[rate_scaled]]) == -1
    return df


def sgd_one_class_svm_detector(df):
    sgd_ocsvm = SGDOneClassSVM(nu=0.05).fit(df[[rate_scaled]])
    df[sgd_one_class_svm_anomaly] = sgd_ocsvm.predict(df[[rate_scaled]]) == -1
    return df


def kmeans_detector(df):
    kmeans = KMeans(n_clusters=2, random_state=42).fit(df[[rate_scaled]])
    centroids = kmeans.cluster_centers_
    distances = pairwise_distances(df[[rate_scaled]], centroids)
    df[k_means_detector_anomaly] = distances.min(axis=1) > np.percentile(distances.min(axis=1), 95)
    return df


def abod_detector(df):
    abod = ABOD()
    abod.fit(df[[rate_scaled]])
    scores = abod.decision_function(df[[rate_scaled]])
    threshold = np.percentile(scores, 5)
    df[abod_detector_anomaly] = scores < threshold
    return df


def knn_detector(df):
    nbrs = NearestNeighbors(n_neighbors=5).fit(df[[rate_scaled]])
    distances, _ = nbrs.kneighbors(df[[rate_scaled]])
    df[knn_detector_anomaly] = distances.mean(axis=1) > np.percentile(distances.mean(axis=1), 95)
    return df


def lstm_detector(df, window_size=10, epochs=20):
    def create_sequences(data, window):
        X, y = [], []
        for i in range(len(data) - window):
            X.append(data[i:i + window])
            y.append(data[i + window])
        return np.array(X), np.array(y)

    X_lstm, y_lstm = create_sequences(df[rate_scaled].values, window_size)
    X_lstm = X_lstm.reshape((X_lstm.shape[0], X_lstm.shape[1], 1))

    lstm_model = Sequential([
        LSTM(64, input_shape=(window_size, 1)),
        Dense(1)
    ])
    lstm_model.compile(loss='mse', optimizer='adam')
    lstm_model.fit(X_lstm, y_lstm, epochs=epochs, verbose=0)

    preds = lstm_model.predict(X_lstm)
    errors = np.abs(preds.flatten() - y_lstm)
    threshold = np.percentile(errors, 95)
    anomalies_lstm = np.concatenate([np.zeros(window_size), errors > threshold])
    df[lstm_detector_anomaly] = anomalies_lstm.astype(bool)
    return df


'''
def lstm_detector(df, rate_col="rate", date_col="date", lookback=10, epochs=20, threshold_percentile=95, add_to_df=True):
    set_seed()  # Fix all randomness

    df = df.copy()
    df.set_index(date_col, inplace=True)

    # Step 1: Scaling
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[[rate_col]])

    # Step 2: Create sequences
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i])
        y.append(scaled[i])
    X, y = np.array(X), np.array(y)

    # Step 3: Define LSTM Model
    model = Sequential([
        LSTM(64, input_shape=(lookback, 1)),
        Dense(1)
    ])
    model.compile(optimizer=Adam(), loss='mse')

    # Step 4: Train model
    model.fit(X, y, epochs=epochs, verbose=0, shuffle=False)

    # Step 5: Predict and calculate error
    y_pred = model.predict(X, verbose=0)
    errors = np.abs(y_pred.flatten() - y.flatten())

    # Step 6: Anomaly threshold
    threshold = np.percentile(errors, threshold_percentile)
    labels = (errors > threshold).astype(int)

    # Step 7: Align with original DataFrame
    full_labels = np.zeros(len(df))
    full_scores = np.zeros(len(df))
    full_labels[lookback:] = labels
    full_scores[lookback:] = errors

    if add_to_df:
        df["lstm_anomaly"] = full_labels.astype(int)
        df["lstm_score"] = full_scores
        df.reset_index(inplace=True)
        return df, threshold
    else:
        return full_labels.astype(int), full_scores, threshold
'''

def autoencoder_detector(df):
    input_dim = df[[rate_scaled]].shape[1]
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(8, activation='relu')(input_layer)
    decoded = Dense(input_dim, activation='linear')(encoded)
    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(df[[rate_scaled]], df[[rate_scaled]], epochs=10, verbose=0)
    df[auto_encoder_detector_recon_error] = np.mean(np.square(df[[rate_scaled]] - autoencoder.predict(df[[rate_scaled]])), axis=1)
    threshold = df[auto_encoder_detector_recon_error].mean() + 2 * df[auto_encoder_detector_recon_error].std()
    df[auto_encoder_detector_anomaly] = df[auto_encoder_detector_recon_error] > threshold
    return df


def ensemble_anomaly_detector(df):
    anomaly_cols = [col for col in df.columns if col.startswith('anomaly_')]
    df[ensemble_detector] = df[anomaly_cols].sum(axis=1) >= (len(anomaly_cols) // 2)
    return df
