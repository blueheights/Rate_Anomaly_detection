# Rate Anomaly Detection Web Service

## Project Structure
- `api/main.py`: Flask API entrypoint
- `services/`: Forecasting and anomaly detection modules
- `utils/`: Data loading utility
- `visuals/`: Visualization tools

## API Endpoint

**POST** `/forecast`  
**Form Data:**
- `file`: CSV file with `date` and `rate` columns
- `steps`: Forecast horizon (default = 10)

**Response:** JSON with forecasts from multiple models.

## To Run

```bash
pip install -r requirements.txt
python api/main.py
```

Send POST request to `http://localhost:5000/forecast`
