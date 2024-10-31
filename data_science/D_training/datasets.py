from torch.utils.data import DataLoader, Dataset
import glob
import numpy as np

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
    

