import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from DataSet import generate_dataset_nonlinear


def run_random_forest_once(random_state_data=42, random_state_split=42, n_samples=500):
    np.random.seed(random_state_data)

    df = generate_dataset_nonlinear(n_samples=n_samples, grid_size=5)

    features = ["LAT", "A", "FI", "DF", "Disp", "interaction"]
    X = df[features]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state_split
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=random_state_split
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "feature_importance": dict(zip(features, model.feature_importances_))
    }

    return results


if __name__ == "__main__":
    results = run_random_forest_once()
    print("Random Forest Accuracy:", results["accuracy"])
    print("Confusion Matrix:\n", results["confusion_matrix"])

    report_df = pd.DataFrame(results["report"]).transpose()
    print(report_df)

    print("\nFeature Importance:")
    for k, v in results["feature_importance"].items():
        print(f"{k}: {v:.4f}")