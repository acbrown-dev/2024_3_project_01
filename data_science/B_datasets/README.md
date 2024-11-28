# B_datasets

Torch Datasets for loading our data.

Contains two files:
```
B_datasets
├── breast_ultrasound_images_dataset.py
├── preprocessing_dataset_with_caching
├── README.md
```
### breast_ultrasound_images_dataset.py
Contains torch dataset classes for interfacing with the raw kaggle folder.
* TumourBUIDataset is used for binary segmentation CancerBUIDataset is used for multiclass
* Datasets have a Preprocessor that loads data in the format expected by our models.
* Datasets have a data augmentation option

### preprocessing_dataset_with_caching
Contains a super class that the Dataset's in breast_ultrasound_images_dataset.py inherit from ensuring a common interface.