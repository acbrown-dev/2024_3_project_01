'''
A script for performing a single training run for the cancer segmentation model using a specified configuration file.

The config file specifies the dataset path, the validation set to use, the mlruns directory, and the run parameters.

USAGE: python cancer_single_run_from_config.py <config_path>
'''
from data_science.D_training.training_utils.train_cancer import mlflow_training_run, RunParams, TRANSFORM_MAPPING
import json
from data_science.B_datasets.breast_ultrasound_images_dataset import CancerBUIDataset
import sys
from dataclasses import dataclass
from typing import Literal
from data_science.D_training.training_utils.splitting_procedure import split_dataset
import torch

@dataclass
class SingleRunConfig:
    dataset_path: str
    mlruns_dir: str 
    validation_set : Literal["val","test"]
    run_params: RunParams


example_json = '''
{
    "dataset_path": "C:/Users/alexc/Desktop/cmpt340final_project/2024_3_project_01/data_science/D_training/datasets/breast_cancer_data/original",
    "validation_set": "test",
    "mlruns_dir": "file:C:/Users/alexc/Desktop/cmpt340final_project/2024_3_project_01/data_science/D_training/mlruns/",
    "run_params":  {
        "model_class": "data_science.C_models.cancer_segmentation_models.FPNModel",
        "encoder_name": "resnet152",
        "loss_weights": [1, 3, 4],
        "learning_rate": 1e-5,
        "num_epochs": 100,
        "transforms": ["RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation"]
    }   
}'''
    

def run_from_config(config_path, train_subset, validation_subset):
    with open(config_path, 'r') as f:
        config = json.load(f)
    config = SingleRunConfig(**config)
    dataset = CancerBUIDataset(
        config.dataset_path
    )
    train_subset, validation_subset, test_subset = split_dataset(dataset)
    if config.validation_set == "test":
        #the subset are torch.utils.data.Subset objects
        # add the indices from the validation set to the training set
        train_subset.indices += validation_subset.indices
        validation_subset = test_subset

    mlflow_training_run(
        RunParams(**config.run_params),
        train_subset,
        validation_subset,
        mlruns_dir=config.mlruns_dir
    )

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python cancer_single_run_from_config.py <config_path>")
        sys.exit(1)
    config_path = sys.argv[1]
    run_from_config(config_path, None, None)