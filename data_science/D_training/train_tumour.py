# ensure you've setup the environment so that our repo is installed as a package
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
import bisect

'''
Functions and classes to be used in training tumour segmentation models.


The main functions are:
train: Training loop for a single epoch.
validate: Validation loop for a single epoch.

Put those two functions in a loop to train a model. See simple_tumour_training.ipynb for an example.
'''



class EarlyStopping:
    '''
    Used to stop training early if the validation loss does not improve for a certain number of epochs.

    Parameters:
    patience (int): Number of epochs to wait before stopping if the validation loss does not improve.
    delta (float): Minimum change in validation loss to be considered an improvement.
    
    Uasge:
    early_stopping = EarlyStopping(patience=5, delta=0)
    for epoch in range(num_epochs):
        val_loss = get_val_loss_somehow()
        ...
        early_stopping(val_loss)
    '''
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0



class CumulativeMetric(ABC):
    '''
    We have many metrics that we want to calculate over the course of training. This class ensures we use a common interface for all of them.
    
    '''
    def __init__(self):
        self.history = []

    @property
    @abstractmethod
    def value(self):
        pass

    def update(self, *args, **kwargs):
        self._update(*args, **kwargs)
        self.history.append(self.value)

    @abstractmethod
    def _update(self, *args, **kwargs):
        pass
        



class MeanIOU(CumulativeMetric):
    '''
    Mean Intersection over Union (IOU) for segmentation. The IOU is the intersection of the predicted mask and the true mask divided by the union of the predicted mask and the true mask. The mean IOU is the average IOU over all images.

    Note that we do not give more weight to images with more tumour pixels. This means that the IOU is not biased towards images with more tumour pixels. This is a good thing because we want to know how well the model is doing on average, not just on the images with the most tumour pixels.
    '''
    
    def __init__(self):
        super().__init__()
        self.total_iou = 0
        self.total_images = 0

    @property
    def value(self):
        if self.total_images == 0:
            return torch.nan
        return self.total_iou / self.total_images

    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        output = output
        mask = mask
        if not torch.any(mask == 1):
            return
        iou = iou_score(output, mask)
        self.total_iou += iou
        self.total_images += 1


class PixelAccuracy(CumulativeMetric):
    '''
    The pixel accuracy is the proportion of pixels that are correctly classified.
    
    '''

    def __init__(self):
        super().__init__()
        self.total_correct = 0
        self.total_pixels = 0

    @property
    def value(self):
        return self.total_correct / self.total_pixels

    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        self.total_correct += (output == mask).sum().item()
        self.total_pixels += mask.nelement()

class MeanLoss(CumulativeMetric):
    
        def __init__(self):
            super().__init__()
            self.total_loss = 0
            self.total_batches = 0
    
        @property
        def value(self):
            return self.total_loss / self.total_batches
    
        def _update(self, loss : torch.Tensor):
            self.total_loss += loss.item()
            self.total_batches += 1

class MedianLoss(CumulativeMetric):
    '''
    Median loss over all batches.
    '''
    def __init__(self):
        super().__init__()
        self.losses = []

    @property
    def value(self):
        return self.losses[len(self.losses) // 2]

    def _update(self, loss : torch.Tensor):
        loss = loss.item()
        bisect.insort(self.losses, loss)

class TPR(CumulativeMetric):
    '''
    TPR for detection of tumours. If an image contains a tumour, how often are any tumour pixels detected?
    
    '''
    def __init__(self):
        super().__init__()
        self.true_positives = 0
        self.total_positive_images = 0

    @property
    def value(self):
        if self.total_positive_images == 0:
            return torch.nan
        return self.true_positives / self.total_positive_images
    
    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        if torch.any(mask == 1):
            self.total_positive_images += 1
            self.true_positives += torch.any(output == 1).item()

class FPR(CumulativeMetric):
    '''
    FPR for detection of tumours. If an image does not contain a tumour, how often are tumour pixels detected?
    '''
    def __init__(self):
        super().__init__()
        self.false_positives = 0
        self.total_negative_images = 0

    @property
    def value(self):
        if self.total_negative_images == 0:
            return torch.nan
        return self.false_positives / self.total_negative_images
    
    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        if not torch.any(mask == 1):
            self.total_negative_images += 1
            self.false_positives += torch.any(output == 1).item()



class FullMetricSummary:
    '''
    To be returned by the validate function. Contains all the metrics we want to track.

    I just wanted this so that we didn't have to unpack a bunch of variables from validate, and so that we could have autocomplete in other files.
    '''
    def __init__(self):
        super().__init__()
        self.mean_iou = MeanIOU()
        self.pixel_accuracy = PixelAccuracy()
        self.mean_loss = MeanLoss()
        self.median_loss = MedianLoss()
        self.tpr = TPR()
        self.fpr = FPR()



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

def validate(model, val_loader, criterion, device, activation_func=None) -> FullMetricSummary:
    '''
    Validation loop for a single epoch.
    '''
    model.eval()
    metrics = FullMetricSummary()
    already_displayed = False
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images : torch.Tensor
            masks : torch.Tensor
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            predicted = (activation_func(outputs) > 0.5).float() 
    
            for image, mask, predicted in zip(images, masks, predicted):
                metrics.mean_iou.update(predicted, mask)
                metrics.pixel_accuracy.update(predicted, mask)
                metrics.mean_loss.update(loss)
                metrics.tpr.update(predicted, mask)
                metrics.fpr.update(predicted, mask)
                metrics.median_loss.update(loss)

                if not already_displayed and metrics.mean_iou.history[-1] < 0.3:
                    print(f'Bad IOU Example, IOU: {metrics.mean_iou.value}')
                    display_perf_visual(image, mask, predicted)
                    already_displayed = True
        

    return metrics

def iou_score(output, mask):
    '''
    Intersection over Union (IOU) for a single image. See: https://en.wikipedia.org/wiki/Jaccard_index

    Pretty much what it sounds like, but only for tumour pixels. We don't care about the background.
    '''
    output = output
    mask = mask
    intersection = (output * mask).sum()
    union = output.sum() + mask.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)

def pixel_accuracy(outputs, masks, activation_func=None, threshold=0.5):
    '''
    Calculate the pixel accuracy for a batch of images.
    '''
    return (outputs == masks).sum() / masks.nelement()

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



