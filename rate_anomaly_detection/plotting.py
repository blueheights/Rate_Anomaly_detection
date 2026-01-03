import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import plotly.graph_objs as go
import numpy as np
import math
from plotly.subplots import make_subplots
from rate_anomaly_detection.utils import generate_red_to_green_scale
from rate_anomaly_detection.constant import date_field, rate_field, method_detail, anomalies_found, title_detail, \
    project_title, marker


def plot_anomalies(df, methods):
    fig = px.line(df, x=date_field, y=rate_field, title= project_title)
    for method in methods:
        fig.add_scatter(
            x=df[date_field][df[method]],
            y=df[rate_field][df[method]],
            mode=marker,
            name=method,
            marker=dict(size=6, line=dict(width=1))
        )
    fig.show()


def plot_anomalies_comparison(summary):
    fig = px.bar(summary.sort_values(anomalies_found, ascending=False),
                 x=method_detail, y=anomalies_found,
                 title=title_detail,
                 text=anomalies_found, color=anomalies_found,
                 color_continuous_scale="Reds")
    fig.update_layout(xaxis_title=method_detail, yaxis_title="Count of Anomalies", xaxis_tickangle=45)
    fig.show()


def plot_forecast_arima(df_arima, df_forecast_arima):
    plt.figure(figsize=(12, 6))
    plt.plot(df_arima.index, df_arima[rate_field], label='Historical')
    plt.plot(df_forecast_arima[date_field], df_forecast_arima['forecast'], label='Forecast (ARIMA)', linestyle='--')
    plt.title("ARIMA Forecast for Rate")
    plt.xlabel("Date")
    plt.ylabel("Rate")
    plt.legend()
    plt.show()


def plot_forecast_prophet(m, forecast_future):
    fig_prophet_forecast = m.plot(forecast_future)
    plt.title("Facebook Prophet - Future Rate Forecast")
    plt.xlabel("Date")
    plt.ylabel("Rate")
    plt.show()


def plot_forecast(df, forecasts, labels, steps):
    future_dates = pd.date_range(start=df[date_field].iloc[-1] + pd.Timedelta(days=1), periods=steps)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[date_field], y=df[rate_field], mode='lines', name='Actual', line=dict(color='black')))

    for forecast, label in zip(forecasts, labels):
        if len(forecast) != len(future_dates):
            print(f"Skipping {label} due to shape mismatch: forecast={len(forecast)}, dates={len(future_dates)}")
            continue
        fig.add_trace(go.Scatter(x=future_dates, y=forecast, mode='lines', name=label))

    fig.update_layout(
        title="Forecast Comparison",
        xaxis_title="Date",
        yaxis_title="Rate",
        template="plotly_white"
    )
    fig.show()


def plot_metrics_heatmap(metrics_list):
    # Convert to DataFrame
    metrics_df = pd.DataFrame(metrics_list)

    # Drop the 'Confusion Matrix' column if it exists
    if 'Confusion Matrix' in metrics_df.columns:
        metrics_df = metrics_df.drop(columns=['Confusion Matrix'])

    # Reshape for heatmap
    metrics_long = metrics_df.melt(id_vars="model", var_name="Metric", value_name="Score")
    #print("metrics_long:", metrics_long)

    # Red to Green scale
    red_to_green_scale = generate_red_to_green_scale(10000, "Spectral")

    # Plot heatmap
    fig = px.density_heatmap(
        metrics_long,
        x="Metric", y="model", z="Score",
        color_continuous_scale=red_to_green_scale,
        text_auto=".20f",
        title="Performance Metrics Heatmap"
    )
    fig.update_layout(
        xaxis_title="Metric",
        yaxis_title="Model",
        coloraxis_colorbar=dict(title="Score")
    )
    fig.show()


def plot_confusion_matrix(metrics_list):
    num_matrices = len(metrics_list)
    cols = 2
    rows = math.ceil(num_matrices / cols)

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[entry['model'] for entry in metrics_list]
    )

    for idx, entry in enumerate(metrics_list):
        if "Confusion Matrix" in entry:
            raw_cm = np.array(entry["Confusion Matrix"], dtype=int)

            # Convert from [[TP, TN], [FP, FN]] to standard format [[TN, FP], [FN, TP]]
            TP, TN = raw_cm[0]
            FP, FN = raw_cm[1]
            cm = np.array([[TP, TN], [FP, FN]])

            # Fixed color grid for TN, FP, FN, TP
            color_grid = [
                ["#66BB6A", "#FFA500"],   # TN, FP
                ["#FF6666", "#ADD8E6"]    # FN, TP
            ]

            annotations = []
            for i in range(2):
                for j in range(2):
                    annotations.append(
                        go.layout.Annotation(
                            text=str(cm[i][j]),
                            x=["Predicted Normal", "Predicted Anomaly"][j],
                            y=["Actual Normal", "Actual Anomaly"][i],
                            xref=f"x{idx+1}" if idx > 0 else "x",
                            yref=f"y{idx+1}" if idx > 0 else "y",
                            showarrow=False,
                            font=dict(color="black", size=16)
                        )
                    )

            fig.add_trace(
                go.Heatmap(
                    z=[[0, 1], [2, 3]],  # Just placeholder values
                    x=["Predicted Normal", "Predicted Anomaly"],
                    y=["Actual Normal", "Actual Anomaly"],
                    showscale=False,
                    colorscale=[
                        [0.0, color_grid[0][0]], [0.25, color_grid[0][0]],
                        [0.25, color_grid[0][1]], [0.5, color_grid[0][1]],
                        [0.5, color_grid[1][0]], [0.75, color_grid[1][0]],
                        [0.75, color_grid[1][1]], [1.0, color_grid[1][1]]
                    ],
                    zmin=0,
                    zmax=3,
                    hoverinfo='skip'
                ),
                row=idx // cols + 1,
                col=idx % cols + 1
            )

            for ann in annotations:
                fig.add_annotation(ann)

    fig.update_layout(
        title_text="Confusion Matrix",
        height=300 * rows,
        width=1200,
        showlegend=False,
        margin=dict(t=100)
    )

    fig.show()
