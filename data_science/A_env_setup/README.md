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