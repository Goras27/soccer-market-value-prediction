# ⚽ Soccer Player Market Value Prediction

**ML-Powered Valuation Engine for Football Analytics**

> A complete, end-to-end machine learning pipeline that predicts the market value of professional soccer players using on-field performance metrics, positional attributes, and league context.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (train models)
python main.py

# Predict a player's value
python predict.py --age 22 --position FW --league "Premier League" --goals 18
```

## Predicting Player Values

After running the pipeline once (`python main.py`), you can predict any player's market value using `predict.py` in three ways:

### Interactive Mode (guided prompts)
```bash
python predict.py
```
You'll be walked through each stat with position-appropriate defaults — just press Enter to accept a default.

### CLI Mode (quick one-liner)
```bash
# Minimal — only specify what you know, rest auto-filled by position
python predict.py --age 24 --position FW --league "La Liga" --goals 15

# Full specification
python predict.py --age 24 --position FW --league "La Liga" \
    --appearances 30 --minutes_played 2400 --goals 15 --assists 7 \
    --international_caps 12 --contract_years_remaining 4 \
    --pass_completion 82 --tackles_per_game 0.5 --dribbles_per_game 2.5
```

### Batch Mode (CSV file)
```bash
# Print results to terminal
python predict.py --csv my_players.csv

# Save results to file
python predict.py --csv my_players.csv --output valuations.csv
```

Your input CSV needs at minimum a `position` column. All other columns are optional and will be filled with position-appropriate defaults. See `python predict.py --help` for all available fields.

## Project Structure

```
soccer-market-value-prediction/
├── main.py                      # 🚀 End-to-end pipeline orchestration
├── predict.py                   # 🔮 Predict player values (CLI/interactive/batch)
├── config.py                    # Constants, paths, hyperparams
├── requirements.txt
├── data/
│   └── players.csv              # Auto-generated realistic dataset
├── src/
│   ├── data_generator.py        # Synthetic data with real distributions
│   ├── data_pipeline.py         # Load, clean, split
│   ├── feature_engineering.py   # Per-90 stats, composites, encoding
│   ├── model_training.py        # 6 models + GridSearchCV tuning
│   ├── predictor.py             # PlayerPredictor class (inference engine)
│   └── evaluation.py            # Metrics + 8 publication-ready plots
└── outputs/
    ├── figures/                 # EDA & evaluation visualizations
    └── models/                  # Saved model + feature engineer
```

## Pipeline Steps

| Step | Module | Description |
|------|--------|-------------|
| 1 | `data_generator.py` | Generate 2,000 realistic player records |
| 2 | `evaluation.py` | Exploratory data analysis plots |
| 3 | `data_pipeline.py` | Clean data + stratified 80/20 split |
| 4 | `feature_engineering.py` | Engineer 25+ features |
| 5 | `model_training.py` | 5-fold cross-validation |
| 6 | `model_training.py` | Train 6 models with hyperparameter tuning |
| 7 | `evaluation.py` | Test-set metrics (MAE, RMSE, R², MAPE) |
| 8 | `evaluation.py` | Visualizations + model export |

## Models

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest (GridSearchCV tuned)
- Gradient Boosting
- XGBoost (GridSearchCV tuned)

## Web App

The project includes an interactive web dashboard:

```bash
# Start the web server (after training)
python app.py

# Open http://localhost:5000 in your browser
```

Search for any player → ESPN data is fetched automatically → model predicts market value → interactive radar chart and stats dashboard.

Features:
- **Live player search** via ESPN's public API
- **Radar chart** showing performance profile (Goals/90, Assists/90, etc.)
- **Stats grid** with 12 key metrics and visual bars
- **What-If Analysis** — edit any stat and recalculate the prediction

## Tech Stack

Python · Scikit-Learn · XGBoost · Pandas · NumPy · Matplotlib · Seaborn · Flask · Chart.js · ESPN API

## Author

Rochak Parajuli — May 2026
