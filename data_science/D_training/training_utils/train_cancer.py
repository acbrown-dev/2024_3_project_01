# ensure you've setup the environment so that our repo is installed as a package
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
import bisect
from data_science.D_training.training_utils.epoch_metric import EpochMetric, EpochSummary
from data_science.D_training.training_utils.train_tumour import MeanIOU, PixelAccuracy, MeanLoss, MedianLoss, TPR, FPR, SingleValueUpdatedMetric, PredictionUpdatedMetric
from data_science.B_datasets.breast_ultrasound_images_dataset import CancerMaskChannels
from typing import Type, Callable
import mlflow
from data_science.D_training.training_utils.mlflow_utils import mlflow_log_run_params, mlflow_log_metrics, mlflow_log_best_metrics, any_metrics_improved, save_model
from data_science.D_training.training_utils.random_functional_transforms import ComposeRandomFunctionalTransformsCreator, RandomHorizontalFlipCreator, RandomVerticalFlipCreator, RandomRotationCreator
import importlib
import torch.nn as nn
import torch.optim as optim
from data_science.D_training.training_utils.splitting_procedure import split_dataset
from dataclasses import dataclass, asdict
import importlib
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
'''
Functions and classes to be used in training cancer segmentation models.


The main functions are:
train: Training loop for a single epoch.
validate: Validation loop for a single epoch.

Put those two functions in a loop to train a model. See simple_tumour_training.ipynb for an example.

I'm starting with the tumour segmentation file and adapting it for cancer segmentation. The metrics below are for single class segmentation. I will need to change them to work with multiclass segmentation.


'''

def create_multiclass_metric(metric_class : PredictionUpdatedMetric, class_idx, num_classes):
    '''
    Create a metric for multiclass segmentation. The metric will only consider the class with index class_idx.
    '''
    class MulticlassMetric(metric_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.class_idx = class_idx
            self.num_classes = num_classes

        def _update(self, prediction : torch.Tensor, mask : torch.Tensor):
            prediction_equals_class_of_interest = (prediction == self.class_idx).float()
            mask = (mask == self.class_idx).float()
            super()._update(prediction_equals_class_of_interest, mask)


    return MulticlassMetric

# These could all be calculated from a confusion matrix. Would simplify things to have a single metric (ConfusionMatrixTable) that can calculate all of these.

BenignMeanIOU : Callable[...,MeanIOU] = create_multiclass_metric(MeanIOU, CancerMaskChannels.BENIGN, 3)
MalignantMeanIOU : Callable[...,MeanIOU] = create_multiclass_metric(MeanIOU, CancerMaskChannels.MALIGNANT, 3)

BenignTPR : Callable[...,TPR] = create_multiclass_metric(TPR, CancerMaskChannels.BENIGN, 3)
MalignantTPR : Callable[...,TPR] = create_multiclass_metric(TPR, CancerMaskChannels.MALIGNANT, 3)

BenignFPR : Callable[...,FPR] = create_multiclass_metric(FPR, CancerMaskChannels.BENIGN, 3)
MalignantFPR : Callable[...,FPR] = create_multiclass_metric(FPR, CancerMaskChannels.MALIGNANT, 3)





class CancerEpochSummary(EpochSummary):
    '''
    To be returned by the validate function. Contains all the metrics we want to track.

    I just wanted this so that we didn't have to unpack a bunch of variables from validate, and so that we could have autocomplete in other files.
    '''
    def __init__(self, detection_threshold_num_pixels=1):
        self.benign_mean_iou = BenignMeanIOU()
        self.malignant_mean_iou = MalignantMeanIOU()
        self.benign_tpr = BenignTPR(detection_threshold_num_pixels=detection_threshold_num_pixels)
        self.malignant_tpr = MalignantTPR(detection_threshold_num_pixels=detection_threshold_num_pixels)
        self.benign_fpr = BenignFPR(detection_threshold_num_pixels=detection_threshold_num_pixels)
        self.malignant_fpr = MalignantFPR(detection_threshold_num_pixels=detection_threshold_num_pixels)  
        self.pixel_accuracy = PixelAccuracy()


        self.mean_loss = MeanLoss()
        self.median_loss = MedianLoss()

    def update(self, prediction : torch.Tensor, arg_maxed_mask : torch.Tensor, loss : torch.Tensor):
        self._update_from_prediction(prediction, arg_maxed_mask)
        self.mean_loss.update(loss)
        self.median_loss.update(loss)

    def _update_from_prediction(self, prediction : torch.Tensor, mask : torch.Tensor):
        for metric in self.__dict__.values():
            if isinstance(metric, PredictionUpdatedMetric):
                metric.update(prediction, mask)
    
    def __str__(self):
        return f'''
                Benign Mean IOU: {self.benign_mean_iou.value:.3f}\n
                Malignant Mean IOU: {self.malignant_mean_iou.value:.3f}\n
                Benign TPR: {self.benign_tpr.value:.3f}\n
                Malignant TPR: {self.malignant_tpr.value:.3f}\n
                Benign FPR: {self.benign_fpr.value:.3f}\n
                Malignant FPR: {self.malignant_fpr.value:.3f}\n
                Pixel Accuracy: {self.pixel_accuracy.value:.3f}\n
                Mean Loss: {self.mean_loss.value:.3f}\n
                Median Loss: {self.median_loss.value:.3f}
                '''
    
    def __repr__(self):
        return self.__str__()
    
    def as_dict(self):
        return {k: v.value for k, v in self.__dict__.items() if isinstance(v, EpochMetric)}
    
    def __iter__(self):
        return iter([v for v in self.__dict__.values() if isinstance(v, EpochMetric)])
    
    


#gpt generated
def train(model, train_loader, criterion, optimizer, device) -> MeanLoss:
    '''
    Training loop for a single epoch.
    
    '''
    model.train()
    running_loss = MeanLoss()
    for images, masks, _ in tqdm(train_loader,leave=False):
        images, masks = images.to(device), masks.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        # for some reason the model is outputting a tensor of shape (B, 1, C,  H, W) instead of (B,C, H, W)
        # outputs = torch.squeeze(outputs, dim=1)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss.update(loss)
    
    return running_loss

def validate(model, val_loader, criterion, device, detection_threshold_num_pixels=1) -> CancerEpochSummary:
    '''
    Validation loop for a single epoch.
    '''
    model.eval()
    metrics = CancerEpochSummary(detection_threshold_num_pixels)
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images : torch.Tensor
            masks : torch.Tensor
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            # outputs = torch.squeeze(outputs, dim=1)
            loss = criterion(outputs, masks)

            predicted = torch.argmax(outputs, 1)
            arg_maxed_masks = torch.argmax(masks, 1)
    
            for image, mask, predicted in zip(images, arg_maxed_masks, predicted):
                metrics.update(predicted, mask, loss)

        

    return metrics


def display_perf_visual(image : torch.Tensor, argmaxed_mask : torch.Tensor, pred : torch.Tensor):
    '''
    Convenince function for plotting an image, mask, and prediction inline. Useful for debugging and in notebooks. Untested outside of notebooks.
    
    '''
    cmap = 'tab20'
    image= image.cpu().numpy().squeeze()
    argmaxed_mask = argmaxed_mask.cpu().numpy()
    pred = pred.cpu().numpy()
    fig, axs = plt.subplots(1, 3, figsize=(20, 20))

    axs[ 0].imshow(image)
    axs[ 0].set_title('Image')
    axs[ 1].imshow(argmaxed_mask,cmap=cmap)
    axs[ 1].set_title('Mask')
    axs[ 2].imshow(pred, cmap=cmap)
    axs[ 2].set_title('Output')
    
    plt.show()

def display_continuous_perf_visual(image : torch.Tensor, mask : torch.Tensor, output : torch.Tensor):
    image= image.cpu().numpy().squeeze()
    #output is a tensor of shape (1, C, H, W) where C are probabilities for each class. Multiply by 255 to get pixel value color corresponding to probability mix
    mask = mask.cpu().numpy().swapaxes(0,2).swapaxes(0,1) 
    output = output.cpu().numpy().swapaxes(0,2).swapaxes(0,1) 
    print(mask.shape)
    print(output.shape)
    fig, axs = plt.subplots(1, 3, figsize=(20, 20))

    axs[ 0].imshow(image)
    axs[ 0].set_title('Image')
    axs[ 1].imshow(mask)
    axs[ 1].set_title('Mask')
    axs[ 2].imshow(output)
    axs[ 2].set_title('Output')
    
    plt.show()



@dataclass
class RunParams:
    model_class: str
    encoder_name: str
    loss_weights: list[float]
    learning_rate: float
    num_epochs: int
    transforms : list[str] #list 

_example_run_param_json = {
    "model_class": "data_science.D_training.models.unet.UNet",
    "encoder_name": "resnet34",
    "loss_weights": [1, 4, 4],
    "learning_rate": 1e-4,
    "num_epochs": 30,
    "transforms": ["RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation"]
}


TRANSFORM_MAPPING = {
    'RandomHorizontalFlip': RandomHorizontalFlipCreator(0.5),
    'RandomVerticalFlip': RandomVerticalFlipCreator(0.5),
    'RandomRotation': RandomRotationCreator(30)
}

def get_file_names(subset : torch.utils.data.Subset):
    return [subset.dataset.image_paths[idx] for idx in subset.indices]


def mlflow_training_run(run_params: RunParams, train_subset, val_subset, mlruns_dir):
    

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=4, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=4, shuffle=True)

    mlflow.set_tracking_uri(mlruns_dir)
    mlflow.set_experiment('Cancer Segmentation')

    # replace with the model you want to train
    model_module = importlib.import_module(".".join(run_params.model_class.split(".")[:-1]))
    model_class = getattr(model_module, run_params.model_class.split(".")[-1])
    model = model_class(encoder_name=run_params.encoder_name, classes=3).cuda()

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(run_params.loss_weights).cuda())

    device = 'cuda'
    optimizer = optim.Adam(model.parameters(), lr=run_params.learning_rate) # suggest 1e-5 for fpn, 1e-4 for unet

    num_epochs = run_params.num_epochs

    best_metrics = None

    if len(run_params.transforms) > 0:
        transform_creator = ComposeRandomFunctionalTransformsCreator(
            transform_creators=[TRANSFORM_MAPPING[transform] for transform in run_params.transforms]
        )
        random_transform_creator = transform_creator
        train_subset.dataset.random_transform_creator = random_transform_creator
    # dataset.random_transform_creator = None
    run_name = f'{run_params.model_class.split(".")[-1]}_{run_params.encoder_name}_lr_{run_params.learning_rate}_loss_weights_{run_params.loss_weights}'
    with mlflow.start_run(run_name=run_name):
        mlflow_log_run_params(asdict(run_params))
        mlflow.log_table(pd.DataFrame(dict(filenames =get_file_names(train_subset))), artifact_file='train_files.json')
        for epoch in tqdm(range(num_epochs)):
            train_subset.dataset.use_transforms()
            train_loss = train(model, train_loader, criterion, optimizer, device)
            train_subset.dataset.dont_use_transforms()
            validation_metrics = validate(model, val_loader, criterion, device)
            mlflow_log_metrics({'train_loss': train_loss.value}, step=epoch)
            mlflow_log_metrics(validation_metrics.as_dict(), step=epoch)

            if best_metrics is None:
                best_metrics = validation_metrics
            # BEST METRICS GETS UPDATED IN THIS FUNCTION
            else:
                improved, best_metrics = any_metrics_improved(best_metrics, validation_metrics)
                if improved:
                    mlflow_log_best_metrics(best_metrics.as_dict())
                    save_model(model, train_loader, epoch)
