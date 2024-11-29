from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np
from torch.utils.data import random_split
import torch
import torchvision.transforms.v2 as transforms
from abc import ABC, abstractmethod
import os
from data_science.D_training.training_utils.random_functional_transforms import ComposeRandomFunctionalTransformsCreator

class Preprocessor(ABC):
    '''This class is for preprocessing the data. The idea is that each dataset will have a preprocessor that transforms the data into the format that the models expect. Optionally, save
    the preprocessed data to disk.

    The preprocessor should have a preprocess method that takes in an image and mask and returns the preprocessed image and mask. 
    '''
    @abstractmethod
    def preprocess(self, image, mask):
        pass

class PreprocessingDatasetWithCaching(Dataset,ABC):
    '''
    All our dataset files will inherit from this class. 

    The idea is this: keep kaggle datasets in their original format. Each dataset class will have a preprocessor that transforms the data into the format that the models expect. Optionally, save
    the preprocessed data to disk.

    Important: Data augmentation is toggled on and off by calling use_transforms() and dont_use_transforms() respectively.
    '''
    def __init__(self, root_dir : str, preprocessor : Preprocessor, cache_dir=None, random_transform_creator : ComposeRandomFunctionalTransformsCreator = None):
        self.root_dir = root_dir
        self.cache_dir = cache_dir
        self.preprocessor = preprocessor
        self.random_transform_creator = random_transform_creator
        self._use_transforms = False


    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor, object]:
        #image_and_mask_location is left general in case different datasets have different ways of storing the image and mask location
        image_path, mask_location = self._get_image_and_mask_location(idx)
        #if cache_dir is set, go through caching logic
        if self.cache_dir is not None:
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir)
            cache_path = f'{self.cache_dir}/{idx}.pt'
            #if the image is not in the cache, preprocess the image and mask and save it to the cache
            if not os.path.exists(cache_path):
                image, mask = self.preprocessor.preprocess(image_path, mask_location)
                torch.save((image, mask), cache_path)
            #if the image is in the cache, load it from the cache
            else:
                image, mask = torch.load(cache_path,weights_only=True)
        else:
        #if no cache, preprocess the image and mask
            image, mask = self.preprocessor.preprocess(image_path, mask_location)
        if self._use_transforms:
            if self.random_transform_creator is None:
                raise ValueError("self.random_transform_creator is None. Set it to a RandomFunctionalTransformCreator before using transforms.")
            transform = self.random_transform_creator.create_transform()
            image = transform(image)
            mask = transform(mask)
            mask = self.fix_multi_channel_mask(mask)
        return image, mask, image_path
    


    
    def fix_multi_channel_mask(self, mask):
        '''Rotation transform can leave mask with pixels with 0's for all channels. Background pixels should have 1 for the first channel and 0 for the rest. This function fixes that.'''
        if mask.shape[0] == 1:
            return mask
        #for pixels that are 0 in all channels, set the first channel to 1
        mask = mask.clone()
        mask[0] += (mask.sum(dim=0) == 0).float()
        return mask

    
    @abstractmethod
    def _get_image_and_mask_location(self, idx):
        pass

    def clear_cache(self):
        for f in glob.glob(f'{self.cache_dir}/*.pt'):
            os.remove(f)

    def use_transforms(self):
        '''Turn on data augmentation. Remember to turn off for validation to get more consistent comparisons between models'''
        self._use_transforms = True

    def dont_use_transforms(self):
        '''Turn off data augmentation'''
        self._use_transforms = False