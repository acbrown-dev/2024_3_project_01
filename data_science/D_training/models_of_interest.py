import segmentation_models_pytorch as smp
import optuna
import torch
MODELS_OF_INTEREST = []

class FPNTumourSegmentation(smp.FPN):
    def __init__(self):
        super().__init__(
            encoder_name='resnet18',
            in_channels=1,
            encoder_depth=5, # this affects expected input spatial dimensions, dont change
            classes=1, # binary classification. If we wanna do malignant vs benign vs normal change this to 3
            activation='sigmoid' # sigmoid activation function for binary classification, change to softmax for multiclass
        )
        self.out_channels = 1

MODELS_OF_INTEREST.append(FPNTumourSegmentation)

#### add the rest of the models here. Use MODELS_OF_INTEREST in any script that needs to iterate through all models of interest. 

if __name__ == "__main__":
    test_model = FPNTumourSegmentation()
    test_model = test_model.cuda()

    print(test_model(torch.randn(1, 1, 256, 256).cuda()))