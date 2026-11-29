import mlflow
from mlflow.tracking import MlflowClient


# MLflow has a few distinct components. "Tracking" is where we record our experiments
# (like a lab notebook). The "Model Registry" is where we store our finalized,
# successful models (like a version-controlled catalog, similar to Git for code).
def register_and_promote_best_model(experiment_name: str, model_registry_name: str):
    """
    Finds the best model from an experiment, registers it, and promotes it to Staging.
    """
    # MlflowClient is our "remote control" to talk to the MLflow server programmatically
    # without needing the UI.
    client = MlflowClient()

    # 1. Get the Experiment ID
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(
            f"Experiment '{experiment_name}' not found. Did you run the training script?"
        )

    # 2. Search for the best run based on test_r2 (assuming higher is better)
    # search_runs acts like a SQL query across all our recorded experiments.
    # We ask it to sort by our R2 metric and only give us the single best result (max_results=1).
    print(f"Searching for the best run in experiment: {experiment_name}...")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_r2 DESC"],
        max_results=1,
    )

    if not runs:
        print("No runs found.")
        return

    best_run = runs[0]
    best_run_id = best_run.info.run_id
    # We use .get() here defensively. If 'test_r2' wasn't logged for some reason,
    # it won't crash the script; it will just return "N/A".
    best_r2 = best_run.data.metrics.get("test_r2", "N/A")
    print(f"Found Best Run ID: {best_run_id} with R2 Score: {best_r2}")

    # 3. Register the Model
    # Since we used autolog() during training, MLflow automatically bundled the
    # model files into a folder named "model" inside the run's artifacts.
    model_uri = f"runs:/{best_run_id}/model"
    print(f"Registering model from URI: {model_uri}...")

    # This creates a new version of the model in the Registry.
    # If the registry name doesn't exist yet, MLflow creates it automatically.
    model_version = mlflow.register_model(model_uri=model_uri, name=model_registry_name)
    print(
        f"Successfully registered model '{model_registry_name}' (Version: {model_version.version})"
    )

    # 4. Promote the Model to "Staging"
    print("Tagging model as 'staging'...")
    # We now use aliases (like "staging" or "production") instead of fixed stages.
    # An alias is essentially a tag that can only point to ONE model version at a time.
    client.set_registered_model_alias(
        name=model_registry_name, alias="staging", version=model_version.version
    )
    # What about archive_existing_versions=True?
    # You don't need it anymore! Because an alias acts like a unique pointer, assigning
    # the "staging" alias to this new version automatically removes it from whatever
    # older version previously held it. The safety feature is built right in!

    print("Promotion complete! Check the MLflow UI to see your registered model.")


if __name__ == "__main__":
    EXPERIMENT_NAME = "AuraWell_Mood_Prediction"
    REGISTRY_NAME = "AuraWell_Mood_Regressor"

    register_and_promote_best_model(EXPERIMENT_NAME, REGISTRY_NAME)
