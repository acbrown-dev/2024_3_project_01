import mlflow
from typing import Union

from data_science.D_training.training_utils.epoch_metric import EpochMetric, EpochSummary
from copy import deepcopy
from mlflow.models.signature import ModelSignature, infer_signature
from mlflow.types.schema import Schema, TensorSpec
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")
import logging

# Suppress warnings from the specific MLflow module
logging.getLogger("mlflow.utils.requirements_utils").setLevel(logging.ERROR)

def mlflow_log_run_params(params):
    for key, value in params.items():
        mlflow.log_param(key, value)

def mlflow_log_metrics(metrics,step):
    for key, value in metrics.items():
        mlflow.log_metric(key, value,step=step)

def mlflow_log_best_metrics(best_metrics: dict):
    for key, value in best_metrics.items():
        mlflow.log_metric(f'best_{key}', value, timestamp=0)



def any_metrics_improved(best_metrics: EpochSummary, current_metrics: EpochSummary) -> tuple[bool, EpochSummary]:
    if best_metrics is None:
        return True, deepcopy(current_metrics)
    any_better = False
    best_metrics = deepcopy(best_metrics)
    for best_metric, new_metric in zip(best_metrics, current_metrics):
        if new_metric.is_better_than(best_metric):
            any_better = True
            best_metric.__dict__ = new_metric.__dict__.copy()
    return any_better, best_metrics
            
def save_model(model, dataloader,epoch):
    warnings.filterwarnings("ignore")
    input_example = next(iter(dataloader))[0][0:1].cuda()
    with torch.no_grad():
        model.eval()
        output_example = model(input_example)
    #make signature
    input_schema = Schema([TensorSpec(shape=input_example.shape, type=np.dtype(np.float32), name='ultrasound_image')])
    output_schema = Schema([TensorSpec(shape=output_example.shape, type=np.dtype(np.float32), name='mask')])
    signature = ModelSignature(inputs=input_schema, outputs=output_schema)
    mlflow.pytorch.log_model(model, f'model_new_best_epoch{epoch}', signature=signature)

