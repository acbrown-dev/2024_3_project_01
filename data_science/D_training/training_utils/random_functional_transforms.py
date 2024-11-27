#import functional torch transforms

import torchvision.transforms.v2 as transforms
import random
from functools import partial
from abc import ABC, abstractmethod


class RandomFunctionalTransformCreator(ABC):
    '''
    This class is for functional transforms that need to be applied randomly. For example, RandomHorizontalFlip.

    The idea is that each dataset will have a preprocessor that transforms the data into the format that the models expect. Optionally, save
    the preprocessed data to disk.

    The preprocessor should have a preprocess method that takes in an image and mask and returns the preprocessed image and mask. 
    '''
    @abstractmethod
    def create_transform(self):
        pass

class RandomHorizontalFlipCreator(RandomFunctionalTransformCreator):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def create_transform(self):
        if random.random() < self.p:
            return transforms.functional.hflip
        return lambda x: x
    
class RandomVerticalFlipCreator(RandomFunctionalTransformCreator):
    def __init__(self, p):
        super().__init__()
        self.p = p
    def create_transform(self):
        if random.random() < self.p:
            return transforms.functional.vflip
    
        return lambda x: x
    
class RandomRotationCreator(RandomFunctionalTransformCreator):
    def __init__(self, max_degrees):
        super().__init__()
        self.max_degrees = max_degrees
    def create_transform(self):
        degrees = random.randint(-self.max_degrees, self.max_degrees)
        return partial(transforms.functional.rotate, angle=degrees)
    

    
class RandomAffineCreator(RandomFunctionalTransformCreator):
    def __init__(self, max_degrees, max_translate, max_scale, max_shear):
        super().__init__()
        self.max_degrees = max_degrees
        self.max_translate = max_translate
        self.max_scale = max_scale
        self.max_shear = max_shear
    def create_transform(self):
        degrees = random.randint(-self.max_degrees, self.max_degrees)
        translate = (random.randint(-self.max_translate, self.max_translate), random.randint(-self.max_translate, self.max_translate))
        scale = (random.uniform(1-self.max_scale, 1+self.max_scale), random.uniform(1-self.max_scale, 1+self.max_scale))
        shear = random.randint(-self.max_shear, self.max_shear)
        return partial(transforms.functional.affine, angle=degrees, translate=translate, scale=scale, shear=shear)
    

class ComposeRandomFunctionalTransformsCreator(RandomFunctionalTransformCreator):
    def __init__(self, transform_creators):
        super().__init__()
        self.transform_creators = transform_creators

    def create_transform(self):
        transform_list = [transform_creator.create_transform() for transform_creator in self.transform_creators]
        def transform(image):
            for t in transform_list:
                image = t(image)
            return image
        return transform
    
