# ensure you've setup the environment so that our repo is installed as a package
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
import bisect
from data_science.D_training.training_utils.epoch_metric import EpochMetric, EpochSummary
import importlib
import torch.nn as nn
import torch.optim as optim
from data_science.D_training.training_utils.splitting_procedure import split_dataset
from dataclasses import dataclass, asdict
import importlib
import mlflow
from data_science.D_training.training_utils.mlflow_utils import mlflow_log_run_params, mlflow_log_metrics, mlflow_log_best_metrics, any_metrics_improved, save_model
from data_science.D_training.training_utils.random_functional_transforms import ComposeRandomFunctionalTransformsCreator, RandomHorizontalFlipCreator, RandomVerticalFlipCreator, RandomRotationCreator


'''
Functions and classes to be used in training tumour segmentation models.


The main functions are:
train: Training loop for a single epoch.
validate: Validation loop for a single epoch.

Put those two functions in a loop to train a model. See simple_tumour_training.ipynb for an example.
'''




class PredictionUpdatedMetric(EpochMetric, ABC):
    def _update(self,prediction, mask):
        super()._update(prediction, mask)

class SingleValueUpdatedMetric(EpochMetric, ABC):
    def _update(self,value):
        super()._update(value)


class MeanIOU(PredictionUpdatedMetric):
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

    def is_better_than(self, other_metric):
        return self.value > other_metric.value


class PixelAccuracy(PredictionUpdatedMetric):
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

    def is_better_than(self, other_metric):
        return self.value > other_metric.value
    
class MeanLoss(SingleValueUpdatedMetric):
    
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

        def is_better_than(self, other_metric):
            return self.value < other_metric.value

class MedianLoss(SingleValueUpdatedMetric):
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

    def is_better_than(self, other_metric):
        return self.value < other_metric.value
    

def is_tumour_mask(mask, threshold_pixels):
    if torch.sum(mask) >= threshold_pixels:
        return True
    return False

class TPR(PredictionUpdatedMetric):
    '''
    TPR for detection of tumours. If an image contains a tumour, how often are any tumour pixels detected?
    
    '''
    def __init__(self, detection_threshold_num_pixels=1):
        super().__init__()
        self.true_positives = 0
        self.total_positive_images = 0
        self.detection_threshold_num_pixels = detection_threshold_num_pixels

    @property
    def value(self):
        if self.total_positive_images == 0:
            return torch.nan
        return self.true_positives / self.total_positive_images
    
    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        if torch.any(mask == 1): #the masks are binary, so we can just check if any pixel is a tumour pixel. Benging and malignant masks always have at least one tumour pixel.
            self.total_positive_images += 1
            if is_tumour_mask(output, self.detection_threshold_num_pixels):
                self.true_positives += 1

    def is_better_than(self, other_metric):
        return self.value > other_metric.value
    


class FPR(PredictionUpdatedMetric):
    '''
    FPR for detection of tumours. If an image does not contain a tumour, how often are tumour pixels detected?
    '''
    def __init__(self, detection_threshold_num_pixels=1):
        super().__init__()
        self.false_positives = 0
        self.total_negative_images = 0
        self.detection_threshold_num_pixels = detection_threshold_num_pixels

    @property
    def value(self):
        if self.total_negative_images == 0:
            return torch.nan
        return self.false_positives / self.total_negative_images
    
    def _update(self, output : torch.Tensor, mask : torch.Tensor):
        if torch.all(mask == 0): #the masks are binary, so we can just check if any pixel is a tumour pixel. Benging and malignant masks always have at least one tumour pixel. normal masks have no tumour pixels.
            self.total_negative_images += 1
            if is_tumour_mask(output, self.detection_threshold_num_pixels):
                self.false_positives += 1

    def is_better_than(self, other_metric):
        return self.value < other_metric.value



class TumourEpochSummary(EpochSummary):
    '''
    To be returned by the validate function. Contains all the metrics we want to track.

    I just wanted this so that we didn't have to unpack a bunch of variables from validate, and so that we could have autocomplete in other files.
    '''
    def __init__(self):
        self.mean_iou = MeanIOU()
        self.pixel_accuracy = PixelAccuracy()
        self.mean_loss = MeanLoss()
        self.median_loss = MedianLoss()
        self.tpr = TPR()
        self.fpr = FPR()

    def update(self, output : torch.Tensor, mask : torch.Tensor, loss : torch.Tensor):
        self._update_from_prediction(output, mask)
        self.mean_loss.update(loss)
        self.median_loss.update(loss)

    def _update_from_prediction(self, output : torch.Tensor, mask : torch.Tensor):
        for metric in self.__dict__.values():
            if isinstance(metric, PredictionUpdatedMetric):
                metric.update(output, mask)

    def __str__(self):
        return f'''
            Mean IOU: {self.mean_iou.value:.3f}\n
            Pixel Accuracy: {self.pixel_accuracy.value:.3f}\n
            Mean Loss: {self.mean_loss.value:.3f}\n
            Median Loss: {self.median_loss.value:.3f}\n
            TPR: {self.tpr.value:.3f}\n
            FPR: {self.fpr.value:.3f}'''
    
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
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss.update(loss)
    
    return running_loss

def validate(model, val_loader, criterion, device, activation_func=None) -> TumourEpochSummary:
    '''
    Validation loop for a single epoch.
    '''
    model.eval()
    metrics = TumourEpochSummary()
    already_displayed = False
    with torch.no_grad():
        for images, masks, _ in val_loader:
            images : torch.Tensor
            masks : torch.Tensor
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            if activation_func is not None:
                predicted = (activation_func(outputs) > 0.5).float()
            else:#sigmoid in model already
                predicted = (outputs > 0.5).float()
    
            for image, mask, predicted in zip(images, masks, predicted):
                metrics.update(predicted, mask, loss)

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

def pixel_accuracy(outputs, masks):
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
    "encoder_name": "resnet152",
    "loss_weights": [1],
    "learning_rate": 1e-4,
    "num_epochs": 30,
    "transforms": ["RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation"]
}


TRANSFORM_MAPPING = {
    'RandomHorizontalFlip': RandomHorizontalFlipCreator(0.5),
    'RandomVerticalFlip': RandomVerticalFlipCreator(0.5),
    'RandomRotation': RandomRotationCreator(30)
}


def mlflow_training_run(run_params: RunParams, dataset):

    train_subset, val_subset, test_subset = split_dataset(dataset)

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=4, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=4, shuffle=True)

    mlflow.set_tracking_uri('./mlruns')
    mlflow.set_experiment('Tumour Segmentation')

    # replace with the model you want to train
    model_module = importlib.import_module(".".join(run_params.model_class.split(".")[:-1]))
    model_class = getattr(model_module, run_params.model_class.split(".")[-1])
    model = model_class(encoder_name=run_params.encoder_name, classes=3).cuda()

    criterion = nn.BCEWithLogitsLoss(weight=torch.tensor(run_params.loss_weights).cuda())

    device = 'cuda'
    optimizer = optim.Adam(model.parameters(), lr=run_params.learning_rate) # suggest 1e-5 for fpn, 1e-4 for unet

    num_epochs = run_params.num_epochs

    best_metrics = None

    if len(run_params.transforms) > 0:
        transform_creator = ComposeRandomFunctionalTransformsCreator(
            transform_creators=[TRANSFORM_MAPPING[transform] for transform in run_params.transforms]
        )

    random_transform_creator = transform_creator
    dataset.random_transform_creator = random_transform_creator
    # dataset.random_transform_creator = None

    with mlflow.start_run():
        mlflow_log_run_params(asdict(run_params))
        for epoch in range(num_epochs):
            train_loss = train(model, train_loader, criterion, optimizer, device)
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

