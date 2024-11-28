import os
import json
import zipfile
import time
from kaggle.api.kaggle_api_extended import KaggleApi;

HOME_DIR = '../../.'

try:
    os.mkdir(os.path.join(HOME_DIR, 'data_engineer/data/test'))
except FileExistsError:
    print("Directory ./test already exists")

BATCH_SIZE = 5
DATASET_SLUG = 'aryashah2k/breast-ultrasound-images-dataset'
SAVE_DIR = os.path.join(HOME_DIR, 'data_engineer/data/test')

api = KaggleApi()
api.authenticate()


# Used to grab the names of files that are to be downloaded
def fetch_metadata():
    # Fetching metadata
    all_files = []
    page_token = None
    first_file_name = ''

    # page_size = # of files grabbed from a page
    page_size = 200
    i = 0
    while True:
        dataset_files = api.dataset_list_files(DATASET_SLUG, page_token=page_token, page_size=page_size)
        page_token = dataset_files.nextPageToken
        if(i == 0):
            first_file_name = dataset_files.files[0].name
            print(f"THIS IS THE FIRST FILE NAME: {first_file_name}")

        elif (dataset_files.files[0].name == first_file_name):
            break

        all_files.extend([file.name for file in dataset_files.files])
        print(f"iteration: {i}")
        # sleep for 1 second to avoid Kaggle api from blocking us
        i += 1
        time.sleep(1)
        
        
    return all_files

# Used to download given file_names in a batch
def download_batch(file_names):
    for file_name in file_names:
        path = file_name.split("/")
        # Get the name of the directory + subdirectory(malign, normal, etc.)
        directory = SAVE_DIR
        for i in range(0, len(path) - 1):
                directory +=  ("/" + path[i])

        # Create directory, if it does not exist
        try:
            os.makedirs(directory)
        except FileExistsError:
            time.sleep(0)
            # print(f"Subdirectory {directory} already exists.")

        # Name of file
        name = path[-1]

        # print(f"Downloading {file_names}...")
        # api.dataset_download_file(DATASET_SLUG, file_name, directory)

# Used to decompress .zip batches that are downloaded
def decompress_files():
    for file in os.listdir(SAVE_DIR):
        if file.endswith(".zip"):
            file_path = os.path.join(SAVE_DIR, file)
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(SAVE_DIR)
            os.remove(file_path)

def fetch_data():
    all_files = fetch_metadata()
    total_files = len(all_files)
    print(total_files)

    # Downloading and decompressing batches 
    for i in range(0, total_files, BATCH_SIZE):
        batch_files = all_files[i:i+BATCH_SIZE]
        print(f"Ingesting batch: {batch_files}")
        download_batch(batch_files)
        decompress_files()

    # Finished
    print(f"All data successfully downloaded and decompressed in {SAVE_DIR}")

if __name__== "__main__":
    fetch_data()