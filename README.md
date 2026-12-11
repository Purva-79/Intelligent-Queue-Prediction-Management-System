# Intelligent Queue Prediction & Management System

A machine learning system that predicts **waiting time** and **queue length** at university services (administrative offices, cafeterias, student service counters), detects peak periods and bottlenecks, and recommends staff allocation to reduce congestion.

## Problem

Students often wait in long queues with no idea how long it will take, and staff are scheduled without data on when demand peaks. This project predicts queues before they form, so students can plan their visit and staff can be allocated where they are needed.

## Features

- Waiting-time prediction (minutes)
- Queue-length prediction
- Peak period detection
- Service bottleneck detection
- Staff allocation recommendations
- Live dashboard with expected wait times
- Alerts when the predicted wait passes a threshold
- REST API for predictions

## How It Works

```
Queue data -> Preprocessing & features -> XGBoost model -> Insights -> Dashboard / API / Alerts
```

1. **Data collection:** queue logs with arrival timestamps, service times and staff on duty.
2. **Feature engineering:** hour, day of week, semester timing, recent arrivals (lag features), staff on duty, exam and holiday flags.
3. **Prediction:** an XGBoost regressor predicts waiting time and queue length.
4. **Insights:** peaks are flagged where predicted demand or wait exceeds a threshold. Bottlenecks come from service-time analysis. Staffing suggestions compare predicted arrivals with counter capacity.
5. **Delivery:** results are served through FastAPI and shown in a Streamlit dashboard.

## Model

**XGBoost Regressor** is trained separately for waiting time and for queue length, using the same features.

- Data is split **by time** (train on older data, test on newer data) to avoid leaking future information.
- Metrics: **MAE** and **RMSE**, compared against a baseline of the average wait for each hour and weekday.
- Feature importance shows which factors drive waits most.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Plotly, Streamlit, FastAPI, GitHub

## Project Structure

```
queue-prediction-system/
├── data/                 # raw and processed queue data
├── notebooks/            # exploration and analysis
├── src/
│   ├── features.py       # feature engineering
│   ├── train.py          # model training and evaluation
│   ├── peaks.py          # peak and bottleneck detection
│   └── staffing.py       # staff allocation recommendations
├── app/
│   ├── api.py            # FastAPI prediction service
│   └── dashboard.py      # Streamlit dashboard
├── models/               # saved trained models
├── requirements.txt
└── README.md
```

## Getting Started

**1. Clone and install**

```bash
git clone https://github.com/<your-username>/queue-prediction-system.git
cd queue-prediction-system
pip install -r requirements.txt
```

**2. Train the model**

```bash
python src/train.py
```

**3. Run the API**

```bash
uvicorn app.api:app --reload
```

**4. Run the dashboard**

```bash
streamlit run app/dashboard.py
```

## Data Format

| Column | Description |
|---|---|
| `timestamp` | Date and time of the slot |
| `service` | Service point (e.g. cafeteria, admin office) |
| `arrivals` | Number of people arriving in the slot |
| `queue_length` | People in the queue |
| `wait_minutes` | Average waiting time |
| `staff_on_duty` | Staff or counters open |
| `is_exam_week` | Exam or event flag |

## Example Prediction

```python
import joblib
model = joblib.load("models/wait_model.joblib")
model.predict(input_df)   # expected wait in minutes
```

## Future Improvements

- Real-time data from counter or ticketing systems
- Mobile-friendly notifications for students
- Multi-day demand forecasting

## Author

**Purva Singh**
