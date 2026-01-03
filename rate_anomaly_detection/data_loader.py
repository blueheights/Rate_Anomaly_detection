import pandas as pd
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

from rate_anomaly_detection.constant import date_field, date_format, rate_scaled, rate_field


def load_data(filepath):
    print("Read the file from location:", filepath)
    dateparse = lambda x: datetime.strptime(x, date_format)
    df = pd.read_csv(filepath, parse_dates=[date_field], date_parser=dateparse)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df[rate_scaled] = MinMaxScaler().fit_transform(df[[rate_field]])
    return df
