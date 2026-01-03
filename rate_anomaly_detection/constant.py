## general attributes
DATA_PATH = "data/rateData_UseCase5.csv"
forecast_steps = 180
date_field = 'date'
date_label = 'Date'
rate_label = 'Rate'
date_format = '%d-%m-%Y'
rate_field = 'rate'
rate_scaled = 'rate_scaled'
method_detail = "Method"
anomalies_found = "Anomalies Found"
actual = 'Actual'
color_black = 'black'
title_detail = "Comparison of Anomalies Detected by Method"
project_title = 'Rate Anomaly Detection'
marker = 'markers'

# performance attributes
precision_label = "Precision"
recall_label = "Recall"
f1_score_label = "F1-Score"
accuracy_label = "Accuracy"
roc_auc_label = "ROC-AUC"
pr_auc_label = "PR-AUC"
confusion_matrix_label = "Confusion Matrix"

# z-score attributes
z_score = 'z_score'
z_score_name = "Z-Score"
z_anomaly = 'anomaly_z'
z_score_value = 3

# isolation forest attributes
isolation_forest_anomaly = 'anomaly_if'
isolation_forest_name = "Isolation Forest"
isolation_forest_contamination_value = 0.05
isolation_forest_random_state = 42
isolation_forest_value = -1

# local outlier factor attributes
local_outlier_factor_total_neighbours = 20
local_outlier_factor_contamination_value = 0.05
local_outlier_factor_anomaly = 'anomaly_lof'
local_outlier_factor_name = "Local Outlier Factor"
local_outlier_factor_value = -1

# robust covariant detector attributes
robust_covariant_contamination_value = 0.05 #0.1
robust_covariant_anomaly ='anomaly_rc'
robust_covariant_name = "Robust Covariance"
robust_covariant_value = -1

# one class svm detector attributes
one_class_svm_contamination_value = 0.05
one_class_svm_anomaly = 'anomaly_ocsvm'
one_class_svm_name = "One-Class SVM"
one_class_svm_value = -1

# sgd one class svm detector attributes
sgd_one_class_svm_contamination_value = 0.05
sgd_one_class_svm_anomaly = 'anomaly_sgd'
sgd_one_class_svm_name = "One-Class SVM (SGD)"
sgd_one_class_svm_value = -1

# k-means detector attributes
k_means_detector_cluster = 2
k_means_detector_state = 42
k_means_detector_anomaly = 'anomaly_kmeans'
k_means_detector_name = "K-Means Clustering"
k_means_detector_min_distance = 1
k_means_detector_max_distance = 95 #90

# abod detector attributes
abod_detector_contamination_value = 0.05 #0.1
abod_detector_threshold = 5
abod_detector_anomaly = 'anomaly_abod'
abod_detector_name = "Angle-Based Outlier Detection"

# knn detector attributes
knn_detector_total_neighbours = 5
knn_detector_anomaly = 'anomaly_knn'
knn_detector_name = "K-Nearest Neighbors"
knn_detector_min_distance = 1
knn_detector_max_distance = 95

# lstm detector attributes
lstm_detector_window_size = 10
lstm_detector_epochs = 20
lstm_detector_anomaly = 'anomaly_lstm'
lstm_detector_name = "LSTM (Time Series)"

# auto encoder detector attributes
auto_encoder_detector_min_distance = 1
auto_encoder_detector_recon_error = 'recon_error'
auto_encoder_detector_anomaly = 'anomaly_ae'
auto_encoder_detector_name ="Autoencoder"
auto_encoder_detector_epochs = 10

# auto encoder detector attributes
ensemble_anomaly_detector_min_distance = 1
ensemble_detector = 'anomaly_ensemble'
ensemble_name = "Ensemble"

# arima forecast attributes
arima_forecast = "anomaly_arima"
arima_name = "ARIMA"

# prophet forecast attributes
prophet_forecast = "anomaly_prophet"
facebook_prophet_name = "Facebook Prophet"
