# Flight Delay Prediction API

A machine-learning classification project that estimates whether a flight will arrive at least 15 minutes late, using information available before departure. The trained model is served through a FastAPI application and packaged with Docker.

## Project Goal

This project predicts whether a flight's arrival delay will be **15 minutes or more**.

The target is defined as:

- `DELAYED = 1` when `ARRIVAL_DELAY >= 15` minutes
- `DELAYED = 0` otherwise

Cancelled flights and rows without an arrival delay are excluded from target creation. This is a classification project, not a time-series forecasting system.

## Dataset

The project uses the **2015 Flight Delays and Cancellations** dataset.

- Source: Kaggle
- Raw dataset size: 5,819,079 rows and 31 columns
- The full dataset was used; it was not reduced to a 300,000-row sample.
- The downloaded CSV is kept locally and is not included in this repository.

## Features and Leakage Prevention

The model uses features available before a flight departs:

- Airline
- Origin and destination airports
- Month and day of week
- Scheduled departure hour
- Distance

Post-departure or outcome-related fields, including arrival delay, departure delay, arrival time, and delay-cause fields, are not used as model inputs. This avoids giving the model information that would not be available at prediction time.

## Exploratory Analysis

The EDA examined arrival delay rates by month, weekday, scheduled departure hour, airline, and the ten busiest origin airports.

Observed patterns in this dataset include:

- Overall delay rate after excluding cancelled flights and rows without an arrival delay: **18.61%**
- Saturday had the lowest weekday delay rate (**15.99%**); Thursday had the highest (**20.01%**).
- The observed delay rate was highest for evening departures, peaking at 20:00 (**26.32%**).
- These are descriptive patterns, not evidence that the category itself causes delays. Some groups also differ in flight volume and route mix.

### EDA Charts

**Arrival delay rate by month**

![Arrival delay rate by month](assets/month_delay.png)

**Arrival delay rate by day of week**

![Arrival delay rate by day of week](assets/weekday_delay.png)

**Arrival delay rate by scheduled departure hour**

![Arrival delay rate by scheduled departure hour](assets/hourly_delay.png)

**Arrival delay rate by airline**

![Arrival delay rate by airline](assets/airline_delay.png)

**Arrival delay rate at the ten busiest origin airports**

![Arrival delay rate at the ten busiest origin airports](assets/origin_airport_delay.png)

## Training and Evaluation

Data was split chronologically by month:

- **Model selection:** Train on January–August; select the model using September validation ROC-AUC.
- **Final evaluation:** Refit the selected model on January–September and evaluate once on October–December.
- The October–December test data was not used to select the model.
- Both classifiers used `class_weight="balanced"`.
- Classification metrics use a probability threshold of `0.5`.

### September Validation Results

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6223 | 0.1809 | 0.5587 | 0.2734 |
| Random Forest | 0.6260 | 0.1769 | 0.6258 | 0.2758 |

Random Forest was selected by validation ROC-AUC.

### October–December Test Results

| Selected model | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.6067 | 0.2684 | 0.1048 | 0.1508 |

The test recall is low: at the default 0.5 threshold, the model identifies only a small fraction of delayed flights. Results are reported as measured; the test set was not used for threshold tuning or model selection.

## API

The API provides:

- `GET /health` — returns the service health status.
- `POST /predict` — returns the estimated delay probability and a binary prediction.

Example request:

```json
{
  "airline": "AA",
  "origin_airport": "JFK",
  "destination_airport": "LAX",
  "month": 7,
  "day_of_week": 5,
  "sched_hour": 18,
  "distance": 2475
}
```

Example response:

```json
{
  "delay_probability": 0.5389,
  "predicted_delayed": true
}
```

The probability is an estimate, not a guarantee. A flight is labelled delayed by the API when the estimated probability is at least `0.5`.

## Run Locally

Create and activate a virtual environment, then install the development dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the endpoints interactively.

Run the tests from the project root:

```powershell
python -m pytest
```

## Run with Docker

Build the image from the project root:

```powershell
docker build -t flight-delay-api .
```

Start the container:

```powershell
docker run --rm -p 8000:8000 flight-delay-api
```

Then open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Limitations

- The dataset covers one year, so the chronological split may reflect seasonal differences and does not establish performance across multiple years.
- The model does not include weather, aircraft turnaround history, or other potentially useful information.
- The default probability threshold of `0.5` produces low test recall. Threshold selection would require a separate validation-based analysis of the precision-recall trade-off.
- This is a flight delay classification project, not a full time-series forecasting system.

## Repository Contents

- `app/` — FastAPI application
- `assets/` — EDA charts displayed above
- `models/` — serialized model and evaluation metrics
- `notebooks/` — exploratory data analysis
- `tests/` — API tests
- `data/` — local dataset files; excluded from Git
- `Dockerfile` — container build and startup instructions
- `requirements.txt` — pinned runtime dependencies
- `requirements-dev.txt` — development and testing dependencies
- `.dockerignore` — files excluded from Docker build context