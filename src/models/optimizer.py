from clearml import Task
from models_for_experiments import train_linear_model, train_random_forest_model

ridge_alphas = [0.01, 0.1, 1.0, 10.0]
rf_configs = [
    {"n_estimators": 50, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 100, "max_depth": 15},
    {"n_estimators": 200, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 15},
]


def run_ridge_experiments():
    results = []
    for alpha in ridge_alphas:
        task = Task.init(
            project_name ='MLOps_project',
            task_name=f'ridge_alpha_{alpha}',
        )
        config = {"alpha": alpha, "random_state": 42, "test_size": 0.2}
        params = task.connect(config)
        model, metrics = train_linear_model(alpha=params["alpha"],
                                            random_state=params["random_state"],
                                            test_size=params["test_size"])
        logger = task.get_logger()
        logger.report_scalar("metrics", "MSE", metrics['MSE'], 0)
        logger.report_scalar("metrics", "MAE", metrics['MAE'], 0)
        task.upload_artifact("model", model)
        task.upload_artifact('coefficients', model.coef_)
        task.upload_artifact('intercept', model.intercept_)

        results.append({"alpha": alpha, **metrics})
        task.close()

    return results


def run_random_forest_grid():
    results = []
    for config in rf_configs:
        task = Task.init(
            project_name='MLOps_project',
            task_name=f'random_forest_estimator_{config["n_estimators"]}_max_depth_{config["max_depth"]}'
        )
        params = task.connect(config)
        model, metrics = train_random_forest_model(
            max_depth=params['max_depth'],
            n_estimators=params['n_estimators'],
            random_state=42,
            test_size=0.2
        )
        logger = task.get_logger()
        logger.report_scalar("metrics", "MSE", metrics['MSE'], 0)
        logger.report_scalar("metrics", "MAE", metrics['MAE'], 0)
        task.upload_artifact("model", model)

        results.append({**config, **metrics})
        task.close()

    return results

if __name__ == '__main__':
    print("Grid Search experiments, Ridge Regression")
    run_ridge_experiments()
    print("GridSearch experiments, Random Forest")
    run_random_forest_grid()
