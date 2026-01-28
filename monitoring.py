from clearml import Task

def init_clearml_service():
    task = Task.init(
        project_name="Stock_Price_Prediction_Production",
        task_name="FastAPI_Inference_Service",
        task_type=Task.TaskTypes.inference,
        reuse_last_task_id=True,
        auto_connect_frameworks=False
    )
    return task, task.get_logger()
