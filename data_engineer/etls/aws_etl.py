import s3fs
import os
from utils.constants import AWS_ACCESS_KEY_ID, AWS_SECRET_KEY

def connect_to_s3():
    try:
        s3 = s3fs.S3FileSystem(anon=False,
        key=AWS_ACCESS_KEY_ID,
        secret=AWS_SECRET_KEY)
        return s3
    except Exception:
        print(Exception)

def create_bucket(s3: s3fs.S3FileSystem, bucket:str):
    try:
        if not s3.exists(bucket):
            s3.mkdir(bucket)
            print(f"Created new bucket {bucket}")
        else:
            print(f"Bucket {bucket} already exists")
    except FileNotFoundError:
        print("The file to be created was not found")

def upload_to_s3(s3: s3fs.S3FileSystem, file_path: str, bucket: str, s3_file_name: str):

    try:
        s3.put(file_path, bucket+s3_file_name)
        print(f"File {s3_file_name} uploaded to s3")
    except FileNotFoundError:
        print(f"File {s3_file_name} was not found")