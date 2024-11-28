from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np
from torch.utils.data import random_split
import torch
import torchvision
from abc import ABC, abstractmethod
import os
from data_science.B_datasets.preprocessing_dataset_with_caching import Preprocessor, PreprocessingDatasetWithCaching
from data_science.D_training.training_utils.random_functional_transforms import ComposeRandomFunctionalTransformsCreator

class CancerMaskChannels:
    NORMAL = 0
    BENIGN = 1
    MALIGNANT = 2

class BreastUltrasoundImagesPreprocessor(Preprocessor):
    def preprocess(self, image_path, mask_paths):
        image = torchvision.io.read_image(image_path)
        masks = [torchvision.io.read_image(mask_path) for mask_path in mask_paths]
        image = self.preprocess_image(image)
        mask = self.preprocess_masks(masks)
        return image, mask
    
    def preprocess_image(self, image) -> torch.Tensor:
        image = self._eliminate_extra_channels(image)
        #make images 256x256
        resize_transform = torchvision.transforms.Resize((256,256))
        image = resize_transform(image)
        image = image.float() / 255.0
        return image.float()
    
    def preprocess_masks(self, masks) -> torch.Tensor:
        masks = [self._eliminate_extra_channels(mask) for mask in masks]
        mask = self._merge_masks(masks)
        #make images 256x256
        resize_transform = torchvision.transforms.Resize((256,256))
        mask = resize_transform(mask)
        mask = mask.clip(0,1)
        return mask.float()

    def _eliminate_extra_channels(self, image : torch.Tensor):
        '''BUI Dataset PNG's have 3 channels, but each channel has the same values. This function eliminates the extra dimensions.
        
        Returns:
        torch.Tensor: A 1 channel image. (1, H, W)
        '''
        return image[0:1]
    
    def _merge_masks(self, masks):
        '''Images with multiple tumours have multiple mask files. This function merges them into one mask. Masks are binary, so OR operation is used.'''
        mask = masks[0]
        for m in masks[1:]:
            mask = torch.logical_or(mask, m)
        return mask.float()
        
  
class BreastUltrasoundImagesPreprocessorForCancerSegmentation(BreastUltrasoundImagesPreprocessor):
    '''When we are doing cancer segmentation, rather than tumour segmentation, we need to convert the masks to multi-channel masks. This class does that.
    The
    '''

    def preprocess(self, image_path : str, mask_paths : str) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = super().preprocess(image_path, mask_paths)
        mask = self._convert_mask_to_cancer_segmentation_mask(mask, image_path)
        return image, mask
    
    def _convert_mask_to_cancer_segmentation_mask(self, mask : torch.Tensor, image_path : str):
        '''The mask is binary. We need to convert it to a multi-channel mask. The channels are as follows:
        Channel 0: Normal
        Channel 1: Benign
        Channel 2: Malignant
        '''
        if "benign" in image_path:
            channel_idx = CancerMaskChannels.BENIGN
        elif "malignant" in image_path:
            channel_idx = CancerMaskChannels.MALIGNANT
        elif "normal" in image_path:
            channel_idx = CancerMaskChannels.NORMAL
        else:
            raise ValueError(f"Unknown mask type for image path: {image_path}")
        new_mask = torch.zeros((3, mask.shape[1], mask.shape[2]))

        if channel_idx != CancerMaskChannels.NORMAL:
            new_mask[channel_idx] = mask.clip(0,1) #doesn't actually matter if this runs when mask is normal, just being explicit

        new_mask[CancerMaskChannels.NORMAL] = (mask == 0)
        return new_mask


class BUIDataset(PreprocessingDatasetWithCaching,ABC):
    def __init__(self,preprocessor, root_dir, cache_dir=None, random_transform_creator : ComposeRandomFunctionalTransformsCreator = None):
        super().__init__(root_dir, preprocessor, cache_dir)
        dir_contents = glob.glob(f"{root_dir}/**/*.png",recursive=True)
        self.mask_paths = [path for path in dir_contents if "mask" in os.path.basename(path)]
        self.image_paths = [path for path in dir_contents if "mask" not in os.path.basename(path)]
        self.random_transform_creator = random_transform_creator


    def _get_image_and_mask_location(self, idx) -> tuple[str, list[str]]:
        image_path = self.image_paths[idx]
        mask_paths = [path for path in self.mask_paths if os.path.basename(image_path).split(".png")[0] in os.path.basename(path)]

        return image_path, mask_paths
    
    def __len__(self):
        return len(self.image_paths)
    
    def get_numpy_image(self, idx) -> np.ndarray:
        return self[idx][0].squeeze().numpy()
    
    def get_numpy_mask(self, idx) -> np.ndarray:
        mask = self[idx][1]
        mask = mask.swapaxes(0,1).swapaxes(1,2) #if has 3 channels, move the channel axis to the end
        return mask.squeeze().numpy() # if 1 channel mask, remove the channel axis

    
class TumourBUIDataset(BUIDataset):
    def __init__(self, root_dir, cache_dir=None, random_transform_creator : ComposeRandomFunctionalTransformsCreator = None):
        super().__init__(BreastUltrasoundImagesPreprocessor(), root_dir, cache_dir, random_transform_creator)

class CancerBUIDataset(BUIDataset):
    def __init__(self, root_dir, cache_dir=None, random_transform_creator : ComposeRandomFunctionalTransformsCreator = None):
        super().__init__(BreastUltrasoundImagesPreprocessorForCancerSegmentation(), root_dir, cache_dir, random_transform_creator)


if __name__ == "__main__":
    dataset = TumourBUIDataset(
        r"./data_science\D_training\datasets\breast_cancer_data\original",
        cache_dir=r"./data_science\D_training\datasets\breast_cancer_data\tumour_preprocess_cache")
    import matplotlib.pyplot as plt
    plt.imshow(dataset.get_numpy_image(0))
    plt.show()
    cancer_dataset = CancerBUIDataset(
        r"./data_science\D_training\datasets\breast_cancer_data\original")
    plt.imshow(cancer_dataset.get_numpy_mask(0))
    plt.show()