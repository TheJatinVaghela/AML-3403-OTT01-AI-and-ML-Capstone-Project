"""
Minimal train-and-evaluate entry point.

Usage (from project root, after placing dataset under data/raw/):

    python -m src.train_pipeline
"""

from __future__ import annotations

from src.data.load_data import load_config, load_raw_dataset, summarize_dataset
from src.data.preprocess import preprocess_pipeline
from src.models.evaluate import compare_models, evaluate_model
from src.models.train import build_model, save_model, train_model


def main() -> None:
    config = load_config()
    df = load_raw_dataset(config)

    target = config["data"]["target_column"]
    summary = summarize_dataset(df, target_column=target)
    print("Dataset summary:")
    print(f"  rows={summary['n_rows']}, cols={summary['n_columns']}")
    print(f"  class_distribution={summary.get('class_distribution')}")
    print(f"  fraud_rate={summary.get('fraud_rate'):.6f}")

    prepared = preprocess_pipeline(df, config)
    use_class_weight = config.get("imbalance", {}).get("method") == "class_weight"
    random_state = config["data"].get("random_state", 42)
    n_jobs = config.get("training", {}).get("n_jobs", -1)

    results = {}
    trained = {}
    for name in config.get("models", {}).get("candidates", ["random_forest"]):
        model = build_model(
            name,
            random_state=random_state,
            n_jobs=n_jobs,
            use_class_weight=use_class_weight,
        )
        model = train_model(model, prepared["x_train"], prepared["y_train"])
        evaluation = evaluate_model(model, prepared["x_test"], prepared["y_test"])
        results[name] = evaluation["metrics"]
        trained[name] = model
        print(f"\n=== {name} ===")
        print(evaluation["classification_report"])

    comparison = compare_models(results)
    print("\nModel comparison (sorted by F1):")
    print(comparison)

    best_name = comparison.index[0]
    out_path = save_model(trained[best_name], filename=f"{best_name}_fraud_model.joblib")
    print(f"\nSaved best model '{best_name}' -> {out_path}")


if __name__ == "__main__":
    main()
