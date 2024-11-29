# D_training

This folder contains scripts and notebooks for training our models. The two main scripts that are part of our pipeline are cancer_hyperparameter_grid_search.py and cancer_single_run_from_config.py.

The models we are comparing come from the [Segmenation Model Pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) library. We've created wrapper classes for them that specify fixed parameters and for the multiclass models, fixes a bug related to a pytorch change.
```
D_training
├── config_files                                #config files for scripts
├── datasets                                    #suggested storage for raw data, optional
├── mlruns                                      #suggested location for mlflow run storage
├── training_utils                              #functions and classes used throughout the scripts and notebooks
├── cancer_hyperparameter_grid_search.py
├── cancer_segmentation_training.ipynb
├── cancer_single_run_from_config.py
├── simple_tumour_training.ipynb
```
### cancer_hyperparameter_grid_search.py
Performs a training run for every combination of the hyperparameters specified in its config files. Logs results to mlflow
for later analysis.

### cancer_segmentation_training.ipynb
Single training run for multiclass model in a notebook. Visualizes performance after every epoch

### cancer_single_run_from_config.py
Performs a single training run for a model and hyperparameters specified in a config. To be used after the grid search to train the final models.


### simple_tumour_training.ipynb
Single training run for binary model in a notebook. Visualizes performance after every epoch

### tune_learning_rate.py

Experiment with optuna for hyperparameter tuning. Discontinued, grid search was easier for us to understand.