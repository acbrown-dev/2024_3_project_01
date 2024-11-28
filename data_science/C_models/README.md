# C_models

This folder contains classes that define our model architectures.

The models we are comparing come from the [Segmenation Model Pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) library. We've created wrapper classes for them that specify fixed parameters and for the multiclass models, fixes a bug related to a pytorch change.
```
C_models
├── attention_unet.py                           
├── cancer_segmentation_models.py                                  
├── tumour_segmentation_models.py                                      
                            
```
### attention_unet.py   
Scrapped. Is a manual translation of a tensorflow implementation of UNet to pytorch. We decided to use model's defined from the SMP library since they allow for consistent comparisons.

### cancer_segmentation_models.py   
Multiclass models that distinguish between normal, benign and malignant pixels. SMP lib class wrappers. Fixes bug in the library where softmax layer expected deprecated interface from pytorch. 

### tumour_segmentation_models.py   
Binary models that distinguish between normal and benign/malignant (tumour) pixels. SMP lib class wrappers.