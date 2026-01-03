import matplotlib

from rate_anomaly_detection.constant import DATA_PATH, forecast_steps
from rate_anomaly_detection.data_loader import load_data
from rate_anomaly_detection.detectors import z_score_detector, isolation_forest_detector, \
    local_outlier_factor_detector, one_class_svm_detector, robust_covariance_detector, sgd_one_class_svm_detector, \
    abod_detector, kmeans_detector, knn_detector, lstm_detector, autoencoder_detector, ensemble_anomaly_detector
from rate_anomaly_detection.evaluation import summarize_anomalies
from rate_anomaly_detection.forecasting import forecast_arima, fit_prophet, \
    forecast_xgboost, forecast_holt_winters, forecast_lstm
from rate_anomaly_detection.performance import performance_metrics
from rate_anomaly_detection.plotting import plot_anomalies, \
    plot_anomalies_comparison, plot_forecast, plot_metrics_heatmap, plot_confusion_matrix
from rate_anomaly_detection.utils import rename_methods

matplotlib.use('TkAgg')  # Fixes PyCharm backend issues


def main():
    df = load_data(DATA_PATH)

    # Run all detectors
    df = z_score_detector(df)
    df = isolation_forest_detector(df)
    df = local_outlier_factor_detector(df)
    df = robust_covariance_detector(df) #comment out for useCase2
    df = one_class_svm_detector(df)
    df = sgd_one_class_svm_detector(df)
    df = kmeans_detector(df)
    df = abod_detector(df)
    df = knn_detector(df)
    df = lstm_detector(df)
    df = autoencoder_detector(df)
    df = ensemble_anomaly_detector(df)

    # Performance Metrics
    metrics_list = performance_metrics(df)

    # Forecasting & anomaly detection
    df_arima = forecast_arima(df, forecast_steps)
    prophet_forecast = fit_prophet(df, forecast_steps)
    df, forecast_model = forecast_holt_winters(df, forecast_steps)
    df, lstm_model = forecast_lstm(df, forecast_steps)
    xgb_model = forecast_xgboost(df, forecast_steps)

    # Summarize anomalies
    summary = summarize_anomalies(df)
    summary = rename_methods(summary)
    #print(summary)

    # Plot
    methods = [col for col in df.columns if col.startswith("anomaly_")]

    plot_anomalies(df, methods)
    plot_anomalies_comparison(summary)
    plot_metrics_heatmap(metrics_list)
    plot_confusion_matrix(metrics_list)
    plot_forecast(df,[df_arima, prophet_forecast, forecast_model, xgb_model, lstm_model],['ARIMA', 'Prophet', 'Holt-Winters', 'XGBoost', 'LSTM'],forecast_steps)

if __name__ == "__main__":
    main()
