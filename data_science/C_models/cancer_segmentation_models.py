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
        self.activation = nn.Softmax(dim=1)

    def forward(self, x):
        output =  super().forward(x)
        return self.activation(output)

