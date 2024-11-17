# ensure you've setup the environment so that our repo is installed as a package
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
import bisect
from data_science.D_training.training_utils.epoch_metrics import EpochMetric
from data_science.D_training.training_utils.train_tumour import MeanIOU, PixelAccuracy, MeanLoss, MedianLoss, TPR, FPR, SingleValueUpdatedMetric, PredictionUpdatedMetric
from data_science.D_training.datasets import CancerSegmentationDataset
from typing import Type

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

BenignMeanIOU : Type[MeanIOU] = create_multiclass_metric(MeanIOU, CancerSegmentationDataset.BENIGN_IDX, 3)
MalignantMeanIOU : Type[MeanIOU] = create_multiclass_metric(MeanIOU, CancerSegmentationDataset.MALIGNANT_IDX, 3)

BenignTPR : Type[TPR] = create_multiclass_metric(TPR, CancerSegmentationDataset.BENIGN_IDX, 3)
MalignantTPR : Type[TPR] = create_multiclass_metric(TPR, CancerSegmentationDataset.MALIGNANT_IDX, 3)

BenignFPR : Type[FPR] = create_multiclass_metric(FPR, CancerSegmentationDataset.BENIGN_IDX, 3)
MalignantFPR : Type[FPR] = create_multiclass_metric(FPR, CancerSegmentationDataset.MALIGNANT_IDX, 3)


class CancerEpochSummary:
    '''
    To be returned by the validate function. Contains all the metrics we want to track.

    I just wanted this so that we didn't have to unpack a bunch of variables from validate, and so that we could have autocomplete in other files.
    '''
    def __init__(self):
        self.benign_mean_iou = BenignMeanIOU()
        self.malignant_mean_iou = MalignantMeanIOU()
        self.benign_tpr = BenignTPR()
        self.malignant_tpr = MalignantTPR()
        self.benign_fpr = BenignFPR()
        self.malignant_fpr = MalignantFPR()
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
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss.update(loss)
    
    return running_loss

def validate(model, val_loader, criterion, device, activation_func=None) -> CancerEpochSummary:
    '''
    Validation loop for a single epoch.
    '''
    model.eval()
    metrics = CancerEpochSummary()
    already_displayed = False
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images : torch.Tensor
            masks : torch.Tensor
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            predicted = torch.argmax(outputs, dim=1)
            arg_maxed_mask = torch.argmax(masks, dim=1)
    
            for image, mask, predicted in zip(images, masks, predicted):
                metrics.update(predicted, arg_maxed_mask, loss)
                if not already_displayed and metrics.mean_iou.history[-1] < 0.3:
                    print(f'Bad IOU Example, IOU: {metrics.mean_iou.value}')
                    display_perf_visual(image, mask, predicted)
                    already_displayed = True
        

    return metrics


def display_perf_visual(image, mask, pred):
    '''
    Convenince function for plotting an image, mask, and prediction inline. Useful for debugging and in notebooks. Untested outside of notebooks.
    
    '''
    fig, axs = plt.subplots(1, 3, figsize=(20, 20))

    axs[ 0].imshow(image.cpu().squeeze())
    axs[ 0].set_title('Image')
    axs[ 1].imshow(mask.cpu().squeeze())
    axs[ 1].set_title('Mask')
    axs[ 2].imshow(pred.cpu().squeeze())
    axs[ 2].set_title('Output')
    
    plt.show()



