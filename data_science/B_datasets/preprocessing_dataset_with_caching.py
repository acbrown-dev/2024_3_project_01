from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np
from torch.utils.data import random_split
import torch
import torchvision.transforms.v2 as transforms
from abc import ABC, abstractmethod
import os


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
    '''
    def __init__(self, root_dir : str, preprocessor : Preprocessor, cache_dir=None):
        self.root_dir = root_dir
        self.transform : transforms.Transform = None
        self.cache_dir = cache_dir
        self.preprocessor = preprocessor


    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor, object]:
        #image_and_mask_location is left general in case different datasets have different ways of storing the image and mask location
        image_path, mask_location = self._get_image_and_mask_location(idx)
        image, mask = self.preprocessor.preprocess(image_path, mask_location)
        if self.cache_dir is not None:
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir)
            cache_path = f'{self.cache_dir}/{idx}.pt'
            if not os.path.exists(cache_path):
                torch.save((image, mask), cache_path)
            else:
                image, mask = torch.load(cache_path,weights_only=True)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return image, mask, image_path
    
    @abstractmethod
    def _get_image_and_mask_location(self, idx):
        pass

    def clear_cache(self):
        for f in glob.glob(f'{self.cache_dir}/*'):
            os.remove(f)