from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np
from torch.utils.data import random_split
import torch
from torchvision import transforms

class TumourSegmentationDataset(Dataset):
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
    

def split_procedure(dataset, train_size=0.7, val_size=0.15, test_size=0.15, random_seed=42):
    torch.manual_seed(random_seed)
    train_size = int(train_size * len(dataset))
    val_size = int(val_size * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    return train_dataset, val_dataset, test_dataset