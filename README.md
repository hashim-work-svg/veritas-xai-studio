# Veritas XAI Studio — Explainable ML & SHAP Dashboard

**Veritas XAI Studio** is an interactive Explainable AI (XAI) and machine learning diagnostics workbench built with **Python**, **scikit-learn**, **SHAP**, and **Plotly Dash**. It trains a real `RandomForestClassifier` on bundled tabular data and renders live SHAP feature importances, classification performance diagnostics, individual prediction waterfalls, feature dependence curves, and interactive what-if counterfactual controls.

![Veritas XAI Studio Preview](./screenshots/preview.png)

![Veritas XAI Studio Classification Stats](./screenshots/secondary.png)

## Highlights

- **Global Feature Attributions (SHAP)** — Mean absolute SHAP importances and permutation importances explaining which features drive model predictions.
- **Model Performance Diagnostics** — Interactive ROC curve, PR curve, confusion matrix, lift curve, calibration plot, and precision/recall threshold sliders.
- **Individual Predictions & Counterfactuals** — Inspect any single row's exact SHAP contribution waterfall and tweak inputs live via the **What-If** simulator.
- **Feature Dependence Explorer** — Drill into nonlinear feature relationships and class-conditional distributions with Plotly interactive charts.
- **Zero Paid APIs & Self-Contained** — Runs locally in Python 3.13 with bundled sample datasets and clean light Flatly Bootstrap styling.

## Tech Stack

- **ML & Explainability:** Python 3.13, scikit-learn, SHAP, pandas, NumPy
- **Interactive UI:** Plotly Dash, Dash Bootstrap Components (Flatly Light Theme)
- **Foundation:** `explainerdashboard` (MIT)

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install explainerdashboard scikit-learn pandas plotly
python run_veritas_demo.py
```

Open [http://127.0.0.1:4346](http://127.0.0.1:4346) in your browser.

## License & Attribution

Customized from the MIT-licensed [`oegedijk/explainerdashboard`](https://github.com/oegedijk/explainerdashboard) project. The original MIT [`LICENSE.txt`](./LICENSE.txt) file is preserved intact in this repository.
