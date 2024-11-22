# ensure you've setup the environment so that our repo is installed as a package
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
import bisect
from data_science.D_training.training_utils.epoch_metric import EpochMetric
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

# These could all be calculated from a confusion matrix. Would simplify things to have a single metric (ConfusionMatrixTable) that can calculate all of these.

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

def validate(model, val_loader, criterion, device) -> CancerEpochSummary:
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
            # outputs = torch.squeeze(outputs, dim=1)
            loss = criterion(outputs, masks)

            predicted = torch.argmax(outputs, 1)
            arg_maxed_masks = torch.argmax(masks, 1)
    
            for image, mask, predicted in zip(images, arg_maxed_masks, predicted):
                metrics.update(predicted, mask, loss)
                if not already_displayed and metrics.benign_mean_iou.history[-1] < 0.3:
                    print(f'Bad Benign IOU Example, IOU: {metrics.benign_mean_iou.value}')
                    display_perf_visual(image, mask, predicted)
                    already_displayed = True
                if not already_displayed and metrics.benign_mean_iou.history[-1] < 0.3:
                    print(f'Bad Malignant IOU Example, IOU: {metrics.malignant_mean_iou.value}')
                    display_perf_visual(image, mask, predicted)
                    already_displayed = True
        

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
    mask = mask.cpu().numpy().swapaxes(0,2).swapaxes(0,1) * 255
    output = output.cpu().numpy().swapaxes(0,2).swapaxes(0,1) * 255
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




