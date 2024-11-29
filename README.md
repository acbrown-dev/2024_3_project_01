# A Comparison of Neural Network Architecture Performance for Semantic Breast Cancer Segmentation: An End-to-End Pipeline

This repository contains code for running a machine learing pipeline that trains image segmentation models. The models are trained to identify cancerous pixels in images from a [breast cancer ultrasound dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset).

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/Ecod3IA05jhHp1KYrYj01wQBK5gpL_jL7p9AC44J8_LUzQ?e=oATHF5) | [Slack channel](https://cmpt340fall2024.slack.com/archives/C07JKF4ND9C) | [Project report](https://www.overleaf.com/1691539153bqkcrzvnxvtj#0040e0) |
| ------------------------------- | ----------------------------------- | ------------------------------------ |

## Video/demo/GIF

Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.

## Table of Contents

1. [Demo](#demo)

2. [Installation](#installation)

3. [Reproducing this project](#repro)

4. [Guidance](#guide)

<a name="demo"></a>

## 1. Example demo

A minimal example to showcase your work

```python
from amazing import amazingexample
imgs = amazingexample.demo()
for img in imgs:
    view(img)
```

### What to find where

The

```bash
repository
├── src                          ## source code of the package itself
├── scripts                      ## scripts, if needed
├── docs                         ## If needed, documentation
├── README.md                    ## You are here
├── requirements.yml             ## If you use conda
```

<a name="installation"></a>

## 2. Installation

In order to run code in the data science directory please follow these steps


1. Install anaconda [here](https://docs.anaconda.com/anaconda/install/)

2. open the anaconda command prompt (on linux or mac just open the terminal)

3. create a new conda environment

    We'll use python 3.11 since pytorch is not yet compatible with newer versions. If we have compatibilit issues with older packages, we can switch to an older version.

    ```
    conda create -n cmpt340 python=3.11 
    ```

4. Install our repo as a module


    Navigate to the folder containing setup.py (data_science/) and run the following line in the anaconda prompt

    ```
    pip install -e .
    ```


5. install required python packages and our repository


     Navigate to data_science/A_env_setup

     ```
     pip install -r requirements.txt
     ```

<a name="repro"></a>

## 3. Reproduction

Run all code with the cmpt340 env active.

1. Dataset installation: run download_kaggle_dataset.py
```
python download_kaggle_dataset.py [target_directory]
```

#### Steps 2 through 4 are only necessary for reproducing our training process, to see our trained example models in action, skip to step 5


2. Perform Hyperparameter tuning

   i. Use example config in data_science/D_training/config_files. Fill out the paths with paths on your system. Run:
```
python cancer_hyperparameter_grid_search.py [path_to_config]
```

   ii. Open mlflow to monitor the experiment. In a terminal, navigate to the directory containing mlruns and run:
```
mlflow ui
```

   iii. Use logged metrics in mlflow to determine optimal hyperparameters

   iiii. Optionally use the cancer_segmentation_training.ipynb notebook to do a single run with visualizations of model performance on validation images after each epoch.

3. Train Final Models

   i. Fill config files for model's of interest. See example config in data_science/D_training/config_files.  Add the optimal hyperparameters identified in step 2 (loss_weights and learning_rate) to the config file for each model Class (architecture).

   For each model run:
   ``` 
   python cancer_single_run_from_config.py [path_to_config]
   ```

4. Copy the trained models from the mlruns directory to data_science/E_compare/final_models/. You can navigate to the artifacts tab of the run for the model in mlflow and copy the path from there.

5. Open the notebook in data_science/E_Compare and run all cells to plot model comparisons.

6. Run app.py in data_science/F_deploy/ to open an interactive webapp that uses our trained models to perform live segmentation.

```
python app.py
```


## 4. Guidance

- Use [git](https://git-scm.com/book/en/v2)
  - Do NOT use history re-editing (rebase)
  - Commit messages should be informative:
    - No: 'this should fix it', 'bump' commit messages
    - Yes: 'Resolve invalid API call in updating X'
  - Do NOT include IDE folders (.idea), or hidden files. Update your .gitignore where needed.
  - Do NOT use the repository to upload data
- Use [VSCode](https://code.visualstudio.com/) or a similarly powerful IDE
- Use [Copilot for free](https://dev.to/twizelissa/how-to-enable-github-copilot-for-free-as-student-4kal)
- Sign up for [GitHub Education](https://education.github.com/)
