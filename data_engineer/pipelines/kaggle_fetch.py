import os
import json
import zipfile
import time
from kaggle.api.kaggle_api_extended import KaggleApi
import sys
from pathlib import Path
import shutil
import s3fs

# TODO: Get rid of this after dag is created
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.constants import SAVE_DIR, BATCH_SIZE, DATASET_SLUG, AWS_BUCKET_NAME
from etls.aws_etl import connect_to_s3, create_bucket, upload_to_s3




# try:
#     os.mkdir(path=SAVE_DIR)
# except FileExistsError:
#     print("Directory ./test already exists")



api = KaggleApi()
api.authenticate()


# Used to grab the names of files that are to be downloaded
def fetch_metadata():
    # Fetching metadata
    all_files = []
    page_token = None
    first_file_name = ''

    # page_size = # of files grabbed from a page
    page_size = BATCH_SIZE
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
    s3 = connect_to_s3()
    create_bucket(s3, AWS_BUCKET_NAME)
    file_i = 0
    for file_name in file_names:

        path = file_name.split("/")
        # Get the name of the directory + subdirectory(malign, normal, etc.)
        directory = SAVE_DIR
        for i in range(0, len(path) - 1):
                if i == 0:
                    directory +=   path[i]
                else:
                    directory += "/" + path[i]

        # Create directory, if it does not exist
        try:
            os.makedirs(directory)
        except FileExistsError:
            time.sleep(0)
            # print(f"Subdirectory {directory} already exists.")


        # Downloading batch
        retry = 0
        downloaded = False
        while retry < 3:
            try:
                # api.dataset_download_file(DATASET_SLUG, file_name, path=str(os.path.dirname(__file__)))
                print(f"Downloaded file {file_i}")
                downloaded = True
                break
                # time.sleep(1)
            except Exception as e:
                print(f"Error: there was an exception ({type(e)}: {e} with {file_name}")
                retry +=1
                time.sleep(2)
                if(retry == 3):
                    downloaded = False
                    break

        file_i = file_i + 1

        if not downloaded:
            continue


        # Uploading to s3
        ############

        last_part_of_name = file_name.split("/")[-1]#e.g. bengign 101...
        first_part_of_name = last_part_of_name.split(" ")[0] #e.g. benging
        print(f"first: {first_part_of_name}, last: {last_part_of_name}")

        downloaded_file_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), file_name)
        print(f"THIS IS THE FILE NAME {downloaded_file_path}")

        while not os.path.exists(downloaded_file_path):
            print(f"File does not exists: {downloaded_file_path}")
        # else:
        #     print(f"File does not exist: {downloaded_file_path}")
        # if os.path.exists(last_part_of_name):
        #     print("IT EXISTS")
        # else:
        #     print(f"IT DOES NOT EXIST {last_part_of_name}")
        #########

        upload_to_s3(s3, downloaded_file_path, AWS_BUCKET_NAME, f"/{first_part_of_name}/{last_part_of_name}")


        # # Deleting locally
        try:
            os.remove(downloaded_file_path)
            print(f"Removed {downloaded_file_path}")
        except FileNotFoundError:
            print(f"{downloaded_file_path} was not found (could not remove).")

# Used to decompress .zip batches that are downloaded
def decompress_files():
    for file in os.listdir(SAVE_DIR):
        print(f"this is what is in {SAVE_DIR}: {file}.")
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
    api.dataset_download_files(DATASET_SLUG, path=str(os.path.dirname(__file__)), unzip=True)
    for i in range(0, total_files, BATCH_SIZE):
        batch_files = all_files[i:i+BATCH_SIZE]
        print(f"Ingesting batch: {batch_files}")
        download_batch(batch_files)
        # decompress_files()


    # Finished
    print(f"All data successfully downloaded and decompressed in {SAVE_DIR}")

if __name__== "__main__":
    fetch_data()