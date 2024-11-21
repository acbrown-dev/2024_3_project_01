from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np
from torch.utils.data import random_split
import torch
from torchvision import transforms

class TumourSegmentationDataset(Dataset):
    '''This dataset is for tumour segmentation (i.e. binary classification of tumour pixels vs non-tumour pixels). 

    The preprocessed dataset contains 3 types of images: malignant, benign, and normal.
    For this dataset, we will treat malignant and benign images as tumour images, and normal images as non-tumour images.
    '''
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.tumour_image_paths = glob.glob(f'{root_dir}/malignant/*.npz') + glob.glob(f'{root_dir}/benign/*.npz')
        self.normal_image_paths = glob.glob(f'{root_dir}/normal/*.npz')

        self.all_image_paths = self.tumour_image_paths + self.normal_image_paths




    def __len__(self):
        return len(self.all_image_paths)

    def __getitem__(self, idx):
        image_path = self.all_image_paths[idx]
        npz_file = np.load(image_path)
        image = npz_file['image'].astype(np.float32)
        mask = npz_file['mask']
        mask = (mask > 0).astype(np.float32) 

        # Reshape the image and mask to be of shape (C, H, W)
        # image is currently of shape (H, W)

        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)


        return image, mask, image_path
    


class CancerSegmentationDataset(Dataset):
    '''This dataset is for **cancer** segmentation.
    
    For this one we distinguish between malignant and benign tumours. So we have 3 total pixel classes: malignant, benign, and normal.\
    '''

    NORMAL_IDX = 0
    BENIGN_IDX = 1
    MALIGNANT_IDX = 2



    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.malignant_image_paths = glob.glob(f'{root_dir}/malignant/*.npz')
        self.benign_image_paths = glob.glob(f'{root_dir}/benign/*.npz')
        self.normal_image_paths = glob.glob(f'{root_dir}/normal/*.npz')

        self.all_image_paths = self.malignant_image_paths + self.benign_image_paths + self.normal_image_paths
        self.dtype = np.float32

    def __len__(self):
        return len(self.all_image_paths)
    
    def __getitem__(self, idx):
        '''The difference here is that here we should expand the mask to have 3 channels, one for each class. 

        Then we should one-hot encode the mask.

        The order is [normal, benign, malignant] as idx 0, 1, 2 respectively. Note that filename distiniguishes between benign and malignant.
        '''

        image_path = self.all_image_paths[idx]
        npz_file = np.load(image_path)
        image = npz_file['image'].astype(self.dtype)
        mask = npz_file['mask']
        mask = (mask > 0).astype(self.dtype)

        
        new_mask = np.zeros((3, mask.shape[0], mask.shape[1]))

        if 'benign' in image_path:
            new_mask[CancerSegmentationDataset.BENIGN_IDX] = mask
        elif 'malignant' in image_path:
            new_mask[CancerSegmentationDataset.MALIGNANT_IDX] = mask
        #all 0s in the mask are normal pixels
        new_mask[CancerSegmentationDataset.NORMAL_IDX] = (mask == 0).astype(self.dtype)
       
        image = np.expand_dims(image, axis=0)

        return image, new_mask, image_path

        


    

def split_procedure(dataset, train_size=0.7, val_size=0.15, test_size=0.15, random_seed=42):
    torch.manual_seed(random_seed)
    train_size = int(train_size * len(dataset))
    val_size = int(val_size * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    return train_dataset, val_dataset, test_dataset