'''
This script is used to run a hyperparameter grid search for the cancer segmentation model.

For each combination of hyperparameters, a training run is executed and the results are logged to mlflow.

Usage: python cancer_hyperparameter_grid_search.py <config_path>

See example_config_json_dict_str for an example of the config file format. Or the data_science\D_training\config_files\cancer_grid_search_example.json
'''

from data_science.D_training.training_utils.train_cancer import mlflow_training_run, RunParams, TRANSFORM_MAPPING
import json
from dataclasses import dataclass
import sys
from data_science.B_datasets.breast_ultrasound_images_dataset import CancerBUIDataset
from tqdm import tqdm
import warnings
from data_science.D_training.training_utils.splitting_procedure import split_dataset
# Suppress all warnings
warnings.filterwarnings("ignore")

@dataclass
class HyperparameterGridSearchConfig:
    benign_loss_weight_range : list[float]
    malignant_loss_weight_range : list[float] #start, stop, step
    learning_rates: list[float]
    fixed_params: RunParams #RunParams
    encoder_names: list[str]
    dataset_path: str
    cache_dir: str
    mlruns_dir: str 


example_config_json_dict = {
    "benign_loss_weight_range": [1,7,1], #start, stop, step
    "malignant_loss_weight_range": [1,7,1], #start, stop, step
    "learning_rates": [0.0001,0.0005,0.001,0.005,0.01],
    "encoder_names": [ "resnet152"],
    "dataset_path": "./data_science/D_training/datasets/breast_cancer_data/original",
    "cache_dir": "./data_science/D_training/datasets/breast_cancer_data/cancer_preprocess_cache",
    "fixed_params": {
        "model_class": "data_science.C_models.cancer_segmentation_models.FPNModel",
        "num_epochs": 80,
        "transforms": ["RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation"]
    }
}

example_config_json_dict_str = '''{
    "benign_loss_weight_range": [1,7,1], #start, stop, step
    "malignant_loss_weight_range": [1,7,1], #start, stop, step
    "learning_rates": [0.0001,0.0005,0.001,0.005,0.01],
    "fixed_params": {
        "model_class": "data_science.C_models.cancer_segmentation_models.FPNModel",
        "num_epochs": 80,
        "dataset_path": r"./data_science/D_training/datasets/breast_cancer_data/original",
        "cache_dir": r"./data_science/D_training/datasets/breast_cancer_data/cancer_preprocess_cache",
        "transforms": ["RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation"]
    }

}
'''

def run_grid_search(config: HyperparameterGridSearchConfig, train_subset, validation_subset, mlruns_dir):
    for benign_loss_weight in tqdm(range(*config.benign_loss_weight_range)):
        for malignant_loss_weight in tqdm(range(*config.malignant_loss_weight_range)):
            for learning_rate in tqdm(config.learning_rates):
                for encoder_name in tqdm(config.encoder_names):
                    fixed_params = config.fixed_params
                    fixed_params["loss_weights"] = [1, benign_loss_weight, malignant_loss_weight]
                    fixed_params["learning_rate"] = learning_rate
                    fixed_params["encoder_name"] = encoder_name
                
                    mlflow_training_run(RunParams(**fixed_params), train_subset, validation_subset, mlruns_dir)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python cancer_hyperparameter_grid_search.py <config_path>")
        sys.exit(1)
    config_path = sys.argv[1]
    with open(config_path) as f:
        config = json.load(f)
    config = HyperparameterGridSearchConfig(**config)

    dataset = CancerBUIDataset(config.dataset_path)
    dataset.clear_cache()
    
    train_subset, validation_subset, _ = split_dataset(dataset)


    run_grid_search(config,train_subset,validation_subset,config.mlruns_dir)
    dataset.clear_cache()
