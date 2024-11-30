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


5. install required python packages


     Navigate to data_science/A_env_setup

     ```
     pip install -r requirements.txt
     ```
6. Download our Best Performing Models from the [Google Drive Link](https://drive.google.com/drive/folders/1oq5Y70B-hUBoQYzLNGpVHZSU_SgME9en?usp=sharing)

Save this folder in data_science/C_models/best_models to ensure the dashboard works in the later step.


<a name="repro"></a>

## 3. Reproduction

Run all code with the cmpt340 env active.

1. Kaggle data engineering extract transform load (ETL) pipeline. Setup this end of the project to automatically (on a monthly basis) upload dataset(s) into AWS s3.

### Docker

If you do not already have docker in your local machine, please ensure you download and run the relevant docker application by following the instructions given [here]([url](https://docs.docker.com/desktop/))

Note: The Data Engineering side of the project is fully containerized using Docker, thus, the setup is very easy to go through. Make sure to do the following:

While in the 2024_03_project_01 directory

```
docker-compose build
```

```
docker-compose up
```

Once these two command lines are complete, you will be able to access the local Apache Airflow server. Thus:

```
Type localhost:8080 in your web browser of choice.
```

To run the DE Kaggle pipeline (with our chosen dataset for extraction), do the following:

```
Click etl_kaggle_pipeline
```

Which is set to run monthly, so please ensure that you ```docker-compose down``` after completing the inspection of the project


#### NOTE regarding API keys: We have uploaded to this Github, fully aware of the potential security risks, the API keys needed to access both the Kaggle API and the AWS S3 API. As per the latter, as it does cost money to upload, and download, to S3, we will be removing, after a few days, accessibility to S3 through the given API key. So, if it is not crucial to the grading of the assignment, we appreciate it if the Airflow DAG is not fully run, as this will ensure that over a thousand image files will be uploaded to our S3, thus hiking up the price which we will have to pay for using the service. As previously stated, the purpose of the project is to simulate an end-to-end data solution project, with a focus on biomedicine, in the Data Science end of the project. Thanks in advance.


For analyzing the contents of the S3, please look at the video provided.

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
