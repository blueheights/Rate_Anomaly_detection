import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.optimizers import Adam
import random
import os

from rate_anomaly_detection.constant import method_detail, \
        z_anomaly, z_score_name, \
        isolation_forest_anomaly, isolation_forest_name, \
        local_outlier_factor_anomaly, local_outlier_factor_name, \
        robust_covariant_anomaly, robust_covariant_name, \
        one_class_svm_anomaly, one_class_svm_name, \
        sgd_one_class_svm_anomaly, sgd_one_class_svm_name, \
        k_means_detector_anomaly, k_means_detector_name, \
        abod_detector_anomaly, abod_detector_name, \
        knn_detector_anomaly, knn_detector_name, \
        lstm_detector_anomaly, lstm_detector_name, \
        auto_encoder_detector_anomaly, auto_encoder_detector_name, \
        arima_forecast, arima_name, \
        prophet_forecast, facebook_prophet_name, \
        ensemble_detector, ensemble_name


def generate_red_to_green_scale(steps, color):
    cmap = plt.get_cmap(color)  # Red to Green
    scale = []

    for i in range(steps + 1):  # e.g., 0 to 10000
        val = i / steps  # value from 0.00000 to 1.00000
        rgba = cmap(val)
        hex_color = mcolors.to_hex(rgba)
        scale.append([round(val, 5), hex_color])

    return scale


def rename_methods(summary):
    method_name_map = {
        z_anomaly: z_score_name,
        isolation_forest_anomaly: isolation_forest_name,
        local_outlier_factor_anomaly: local_outlier_factor_name,
        robust_covariant_anomaly: robust_covariant_name,
        one_class_svm_anomaly: one_class_svm_name,
        sgd_one_class_svm_anomaly: sgd_one_class_svm_name,
        k_means_detector_anomaly: k_means_detector_name,
        abod_detector_anomaly: abod_detector_name,
        knn_detector_anomaly: knn_detector_name,
        lstm_detector_anomaly: lstm_detector_name,
        auto_encoder_detector_anomaly: auto_encoder_detector_name,
        arima_forecast: arima_name,
        prophet_forecast: facebook_prophet_name,
        ensemble_detector: ensemble_name
    }
    summary[method_detail] = summary[method_detail].map(method_name_map)
    return summary


# Set reproducible seed
SEED = 42
def set_seed(seed=SEED):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)