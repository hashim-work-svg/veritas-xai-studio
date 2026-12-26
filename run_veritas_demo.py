"""Veritas XAI Studio — Explainable ML & SHAP Interactive Workbench.

Trains a scikit-learn RandomForestClassifier on the bundled Titanic survival
dataset (via explainerdashboard.datasets) and launches an interactive Plotly
Dash + SHAP explainability dashboard on 127.0.0.1:4346.

Customized from the MIT-licensed oegedijk/explainerdashboard project.
"""
from __future__ import annotations

import os
import dash_bootstrap_components as dbc
from sklearn.ensemble import RandomForestClassifier
from explainerdashboard import ClassifierExplainer, ExplainerDashboard
from explainerdashboard.datasets import titanic_survive, feature_descriptions


def build_dashboard() -> ExplainerDashboard:
    X_train, y_train, X_test, y_test = titanic_survive()
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    explainer = ClassifierExplainer(
        model,
        X_test,
        y_test,
        cats=["Sex", "Deck", "Embarked"],
        descriptions=feature_descriptions,
        labels=["Did Not Survive", "Survived"],
        target="Survival Outcome",
        index_name="Passenger",
    )

    db = ExplainerDashboard(
        explainer,
        title="Veritas XAI Studio — Explainable ML Workbench",
        header_hide_title=False,
        header_hide_selector=False,
        shap_interaction=False,
        importances=True,
        model_summary=True,
        contributions=True,
        whatif=True,
        shap_dependence=True,
        decision_trees=False,
        bootstrap=dbc.themes.FLATLY,
        description=(
            "Interactive SHAP feature attribution, ROC/precision-recall diagnostics, "
            "individual prediction breakdowns, and live what-if counterfactual simulation."
        ),
    )
    return db


def main() -> None:
    host = os.environ.get("VERITAS_HOST", "127.0.0.1")
    port = int(os.environ.get("VERITAS_PORT", "4346"))
    db = build_dashboard()
    db.run(host=host, port=port, use_waitress=False, debug=False)


if __name__ == "__main__":
    main()
