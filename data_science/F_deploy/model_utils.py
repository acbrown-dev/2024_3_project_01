'''
This module contains utility functions to load a model and use it to segment cancer in an image.

Intended to be used in the dashboard. For example usage see model_utils_example.ipynb
'''


import torch
import torch.nn as nn
import mlflow
from data_science.B_datasets.breast_ultrasound_images_dataset import BreastUltrasoundImagesPreprocessorForCancerSegmentation
from PIL import Image
import torchvision
import numpy as np

def load_cancer_model(mlrun_model_dir : str) -> nn.Module:
    model = mlflow.pytorch.load_model(mlrun_model_dir)
    return model

def segment_cancer_image_with_model(model : nn.Module, image : Image.Image, device='cpu') -> np.ndarray:
    model.to(device)
    preprocessor = BreastUltrasoundImagesPreprocessorForCancerSegmentation()
    image = torchvision.transforms.ToTensor()(image)*255 #ToTensor() converts to [0,1], so we multiply by 255 to get [0,255] because the preprocessor expects that
    image = preprocessor.preprocess_image(image)
    image = image.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        image = model(image)
    image = image.squeeze(0)
    image = image.permute(1, 2, 0)
    image = image.cpu().numpy()
    return image