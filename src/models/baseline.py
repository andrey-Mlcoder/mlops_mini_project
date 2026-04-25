from clearml import Task, Logger
from models_for_experiments import train_linear_model, train_random_forest_model

config = {
    # Общие параметры
    "random_state": 42,
    "test_size": 0.2,

    # Параметры для Ridge
    "ridge_alpha": 1.0,

    # Параметры для Random Forest
    "rf_max_depth": 10,
    "rf_min_samples_split": 2,
}

task = Task.init(project_name='MLOps_project', task_name='ridge_baseline')
params = task.connect(config)
task.get_parameters(cast=True)
logger : Logger = task.get_logger()
model, metrics = train_linear_model(alpha=params['ridge_alpha'],
                                     random_state=params['random_state'],
                                     test_size=params['test_size']
                                    )
logger.report_scalar("metrics", "MSE", value=metrics['MSE'], iteration=0)
logger.report_scalar("metrics", "MAE", value=metrics['MAE'], iteration=0)
task.upload_artifact('model', model)
task.upload_artifact('coefficients', model.coef_)
task.upload_artifact('intercept', model.intercept_)
task.close()

task = Task.init(project_name='MLOps_project', task_name='random_forest_baseline')
params = task.connect(config)
task.get_parameters(cast=True)
model, metrics = train_random_forest_model(max_depth=params['rf_max_depth'],
                                           min_samples_split=params['rf_min_samples_split'],
                                           random_state=params['random_state'],
                                           test_size=params['test_size'],
                                            )
logger : Logger = task.get_logger()
logger.report_scalar("metrics", "MSE", value=metrics['MSE'], iteration=0)
logger.report_scalar("metrics", "MAE", value=metrics['MAE'], iteration=0)
task.upload_artifact('model', model)
task.close()
