import os
import configparser

parser = configparser.ConfigParser()
parser.read(os.path.join(os.path.dirname(__file__), '../config/config.conf'))
HOME_DIR = '../.'

SAVE_DIR = 'data/'
BATCH_SIZE = 200
DATASET_SLUG = 'aryashah2k/breast-ultrasound-images-dataset'

# AWS
AWS_ACCESS_KEY_ID = parser.get('aws', 'aws_access_key_id')
AWS_SECRET_KEY = parser.get('aws', 'aws_secret_key')
AWS_REGION = parser.get('aws', 'aws_region')
AWS_BUCKET_NAME = parser.get('aws', 'aws_bucket_name')