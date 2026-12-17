# Spotter Freight Rate Prediction

Predict freight rates from shipment features (origin, destination, distance, weight, equipment type, pickup date, etc.).

## Project Structure

```
Spotter-Freight-Rate-Prediction/
├── data/
│   ├── train_test.csv                      # Training / test data (placeholder header — replace with real data)
│   ├── validation.csv                      # Validation data (placeholder header — replace with real data)
│   ├── validation_predictions_template.csv # Required prediction format: id,prediction
│   └── december_chart_inputs.csv           # Inputs for December actual vs predicted chart
├── notebooks/
│   └── 01_data_exploration.ipynb           # EDA notebook
├── src/                                    # Reusable training / feature code (TODO)
├── models/                                 # Trained models (e.g. model.pkl)
├── reports/                                # Charts, metrics, write-ups
├── scorer_results/                         # Scorer outputs (predictions.csv)
├── score.py                                # Scoring entry point
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. Place the real dataset in `data/train_test.csv` and `data/validation.csv`
   (adjust headers in the placeholder CSVs to match the actual columns).
2. Explore: open `notebooks/01_data_exploration.ipynb`.
3. Train a model and save it to `models/model.pkl` (TODO).
4. Score:

   ```bash
   python score.py --input data/validation.csv --output scorer_results/predictions.csv
   ```

5. Fill `data/validation_predictions_template.csv` format (`id,prediction`)
   and `data/december_chart_inputs.csv` (`date,actual_rate,predicted_rate`)
   for evaluation / charting.

> **Note:** CSV files currently contain only placeholder headers and
> `score.py` is a scaffold — wire up the trained model before use.
