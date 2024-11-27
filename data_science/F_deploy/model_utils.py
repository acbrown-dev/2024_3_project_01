import torch
import torch.nn as nn
import mlflow
from B_datasets.breast_ultrasound_images_dataset import BreastUltrasoundImagesPreprocessorForCancerSegmentation
from PIL import Image
import torchvision

def load_cancer_model(mlrun_model_dir) -> nn.Module:
    model = mlflow.pytorch.load_model(mlrun_model_dir)
    return model

def segment_cancer_image_with_model(model, image : Image.Image):
    preprocessor = BreastUltrasoundImagesPreprocessorForCancerSegmentation()
    image = torchvision.transforms.ToTensor()(image)
    image = preprocessor.preprocess_image(image)
    image = image.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        return model(image)