# Breast Cancer Detection and Segmentation Methods

This repository is a template for your CMPT 340 course project.
Replace the title with your project title, and **add a snappy acronym that people remember (mnemonic)**.

Our project involves developing and evaluating image segmentation techniques to accurately detect and segment cancerous regions, which could be adapted to detect lung cancer by applying similar segmentation models to medical imaging data. This approach helps in identifying and isolating areas of concern within lung scans.

## Important Links

| [Timesheet](https://google.com) | [Slack channel](https://google.com) | [Project report](https://google.com) |
| ------------------------------- | ----------------------------------- | ------------------------------------ |

- Timesheet: Link your timesheet (pinned in your project's Slack channel) where you track per student the time and tasks completed/participated for this project/
- Slack channel: Link your private Slack project channel.
- Project report: Link your Overleaf project report document.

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

Explain briefly what files are found where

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

Provide sufficient instructions to reproduce and install your project.
Provide _exact_ versions, test on CSIL or reference workstations.

0. Clone this repo:

   ```
   git clone git@github.com:sfu-cmpt340/2024_3_project_01.git
   cd 2024_3_project_01
   ```

1. Install [miniconda](https://docs.anaconda.com/miniconda/)

2. Run the following:

   ```
   conda env create -n biom -f requirements.yml
   ```

3. Activate your virtual environment:

   ```
   conda activate biom
   ```

4. To check all installed packages in conda:

   ```
   conda list
   ```

<a name="repro"></a>

## 3. Reproduction

Demonstrate how your work can be reproduced, e.g. the results in your report.

```bash
mkdir tmp && cd tmp
wget https://yourstorageisourbusiness.com/dataset.zip
unzip dataset.zip
conda activate amazing
python evaluate.py --epochs=10 --data=/in/put/dir
```

Regarding Kaggle API key(s):

After download your kaggle.json api information from https://www.kaggle.com/docs/api use:

```
vi ~/.zshrc
```

to access the .zshrc to store the your Kaggle API information, which you want to set in the following format:

```
export KAGGLE_USERNAME="{your username}"
export KAGGLE_KEY="{your key}"
```

Data can be found at ...
Output will be saved in ...

<a name="guide"></a>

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
