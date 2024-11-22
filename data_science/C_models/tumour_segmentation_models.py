import segmentation_models_pytorch as smp
from data_science.C_models.attention_unet import AttentionUNetFixed
import optuna
import torch
MODELS_OF_INTEREST = []

#consider making more parameters configurable. For a consistent intialization interface I am defining all the parameters here.

class FPNTumourSegmentation(smp.FPN):
    def __init__(self, encoder_name="resnet152"):
        super().__init__(
            encoder_name=encoder_name,
            in_channels=1,
            encoder_depth=5, # this affects expected input spatial dimensions, dont change
            classes=1, # binary classification. If we wanna do malignant vs benign vs normal change this to 3
            activation=None # sigmoid for binary classification, softmax for multiclass
        )
        self.out_channels = 1

MODELS_OF_INTEREST.append(FPNTumourSegmentation)


class UNETTumourSegmentation(smp.Unet):
    def __init__(self,encoder_name="resnet152"):
        super().__init__(
            encoder_name="resnet152",
            in_channels=1,
            encoder_depth=5, # this affects expected input spatial dimensions, dont change
            classes=1, # binary classification. If we wanna do malignant vs benign vs normal change this to 3
            activation=None # sigmoid for binary classification, softmax for multiclass
        )
        self.out_channels = 1

MODELS_OF_INTEREST.append(UNETTumourSegmentation)

class MYUNETTumourSegmentation(AttentionUNetFixed):
    def __init__(self):
        super().__init__(
            image_channels=1,
            image_height=256,
            image_width=256,
            num_classes=1,
            use_batch_normalization=True
        )
        self.out_channels = 1



#### add the rest of the models here. Use MODELS_OF_INTEREST in any script that needs to iterate through all models of interest. 

if __name__ == "__main__":
    test_model = UNETTumourSegmentation()
    test_model = test_model.cuda()

    print(test_model(torch.randn(1, 1, 256, 256).cuda()))