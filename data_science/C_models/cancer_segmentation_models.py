'''
Wrapper classes for segmentation_models_pytorch models. These classes are used to create the models and specify the output activation function.


'''


import segmentation_models_pytorch as smp
import torch.nn as nn



class FPNModel(smp.FPN):
    def __init__(self,encoder_name="resnet152", in_channels=1, classes=3,  encoder_depth=5):
        super().__init__(
            encoder_name=encoder_name,
            in_channels=in_channels,
            encoder_depth=encoder_depth,
            classes=classes,
            activation=None
        )
        self.out_channels = 3
        self.activation = nn.Softmax(dim=1) # smp doesn't specify dimension for softmax. Pytorch used to default to dim=1, but now requires it to be specified. So we set activation to None above and add the softmax layer here.

    def forward(self, x):
        output =  super().forward(x)
        return self.activation(output)


class UNetModel(smp.Unet):
    def __init__(self,encoder_name="resnet152", in_channels=1, classes=3,  encoder_depth=5):
        super().__init__(
            encoder_name=encoder_name,
            in_channels=in_channels,
            encoder_depth=encoder_depth, # this affects expected input spatial dimensions, dont change
            classes=classes, # binary classification. If we wanna do malignant vs benign vs normal change this to 3
            activation=None # sigmoid for binary classification, softmax for multiclass
        )
        self.out_channels = 3
        self.activation = nn.Softmax(dim=1) 

class DeepLabModel(smp.DeepLabV3Plus):
    def __init__(self,encoder_name="resnet152", in_channels=1, classes=3,  encoder_depth=5):
        super().__init__(
            encoder_name=encoder_name,
            in_channels=in_channels,
            encoder_depth=encoder_depth, # this affects expected input spatial dimensions, dont change
            classes=classes, # binary classification. If we wanna do malignant vs benign vs normal change this to 3
            activation=None # sigmoid for binary classification, softmax for multiclass
        )
        self.out_channels = 3
        self.activation = nn.Softmax(dim=1) 

    def forward(self, x):
        output =  super().forward(x)
        return self.activation(output)