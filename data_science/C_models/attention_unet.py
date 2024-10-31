from torch import nn
import torch
'''
In this file we implement the Attention U-Net model. 

We copy the architecture from this kaggle project: https://www.kaggle.com/code/utkarshsaxenadn/breast-cancer-image-segmentation-attention-unet/notebook 

The kaggle project implements the Attention U-Net model in TensorFlow. We have converted it to pytorch.

'''

POOL_DOWNSCALE_FACTOR = 2

ATTENTION_DOWNSCALE_FACTOR = 2

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, conv_kernel_size=3, dropout_rate=0.2, pooling=True, **kwargs):
        super().__init__(**kwargs)

        #save input arguments for inspection
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv_kernel_size = conv_kernel_size
        self.dropout_rate = dropout_rate
        self.pooling = pooling

        #block layers
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=conv_kernel_size, stride=1, padding=(conv_kernel_size-1)//2)
        self.activation1 = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=conv_kernel_size, stride=1, padding=(conv_kernel_size-1)//2)
        self.activation2 = nn.ReLU()
        self.pool = nn.MaxPool2d(POOL_DOWNSCALE_FACTOR)

    def forward(self, x):
        x = self.conv1(x)
        x = self.activation1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.activation2(x)
        before_pooling = x
        if self.pooling:
            x = self.pool(x)
            return x, before_pooling
        else:
            return before_pooling


class DecoderBlock(nn.Module):
    def __init__(self, encoded_num_channels, out_channels, scale_factor=2, dropout_rate=0.2, **kwargs):

        
        super().__init__(**kwargs)
        
        #save input arguments for inspection
        self.pooled_num_channels = encoded_num_channels
        self.out_channels = out_channels
        self.dropout_rate = dropout_rate

        #block layers
        self.upsample = nn.Upsample(scale_factor=POOL_DOWNSCALE_FACTOR, mode='bilinear')
        #re-encode
        self.encoder = EncoderBlock(encoded_num_channels + out_channels, out_channels, pooling=False)

    def forward(self, encoded, attention):
        x = self.upsample(encoded)
        x = torch.cat([x, attention], dim=1)
        x = self.encoder(x)
        return x
    

class AttentionGate(nn.Module):
    def __init__(self, in_channels, num_conv_filters, use_batch_normalization : bool, conv_kernel_size = 3, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.output_channels = num_conv_filters
        self.use_batch_normalization = use_batch_normalization
        self.conv_kernel_size = conv_kernel_size

        self.normal = nn.Conv2d(in_channels, num_conv_filters, kernel_size=conv_kernel_size, stride=1, padding=(conv_kernel_size-1)//2)
        self.normal_activation = nn.ReLU()
        # down layer halves the spatial dimensions of the unpooled right input
        self.down = nn.Conv2d(num_conv_filters, num_conv_filters, kernel_size=conv_kernel_size, stride=ATTENTION_DOWNSCALE_FACTOR, padding=(conv_kernel_size-1)//2)
        self.down_activation = nn.ReLU()
        # learn layer generates single channel tensor. This tensor is multiplied with earlier tensor to focus attention.
        self.learn = nn.Conv2d(num_conv_filters, 1, kernel_size=1, stride=1, padding=0)
        self.learn_activation = nn.Sigmoid()
        self.resample = nn.Upsample(scale_factor=2, mode='bilinear') # upsample to original spatial dimensions

        # dunno what batch normalization is for
        if use_batch_normalization:
            self.batch_norm = nn.BatchNorm2d(num_conv_filters)

    def forward(self, x, y):
        x = self.normal(x)
        x = self.normal_activation(x)
        skip = self.down(y)
        skip = self.down_activation(skip)
        x = torch.add(x, skip)
        x = self.learn(x)
        x = self.learn_activation(x)
        x = self.resample(x)
        x = torch.mul(x, y)

        if self.use_batch_normalization:
            x = self.batch_norm(x)
        return x
    
class AttentionUNetFixed(nn.Module):


    def __init__(self, 
                image_channels,
                image_height, 
                image_width,
                num_classes,
                use_batch_normalization=True, 
                **kwargs):
        
        super().__init__(**kwargs)
        self.image_channels = image_channels
        self.image_width = image_width
        self.image_height = image_height
        self.num_classes = num_classes



        self.use_batch_normalization = use_batch_normalization
        self.num_encoder_out_channels_start = 32


        self.encoder1 = EncoderBlock(image_channels, self.num_encoder_out_channels_start, pooling=True, dropout_rate=0.1)
        self.e2_out_channels = self.num_encoder_out_channels_start*2

        self.encoder2 = EncoderBlock(self.num_encoder_out_channels_start,self.e2_out_channels, pooling=True,dropout_rate=0.1)
        self.e3_out_channels = self.e2_out_channels*2
        self.encoder3 = EncoderBlock(self.e2_out_channels, self.e3_out_channels, pooling=True)
        self.e4_out_channels = self.e3_out_channels*2
        self.encoder4 = EncoderBlock(self.e3_out_channels, self.e4_out_channels, pooling=True)

        self.final_encoder_out_channels = self.e4_out_channels*2
        self.final_encoder = EncoderBlock(self.e4_out_channels, self.final_encoder_out_channels, pooling=False)


        self.attention_gate1 = AttentionGate(self.final_encoder_out_channels, self.e4_out_channels, self.use_batch_normalization)
        self.decoder1 = DecoderBlock(self.final_encoder_out_channels,self.e4_out_channels, POOL_DOWNSCALE_FACTOR)

        self.attention_gate2 = AttentionGate(self.e4_out_channels, self.e3_out_channels, self.use_batch_normalization)
        self.decoder2 = DecoderBlock(self.e4_out_channels, self.e3_out_channels, POOL_DOWNSCALE_FACTOR)

        self.attention_gate3 = AttentionGate(self.e3_out_channels, self.e2_out_channels, self.use_batch_normalization)
        self.decoder3 = DecoderBlock(self.e3_out_channels, self.e2_out_channels, POOL_DOWNSCALE_FACTOR,dropout_rate=0.1)

        self.attention_gate4 = AttentionGate(self.e2_out_channels, self.num_encoder_out_channels_start, self.use_batch_normalization)
        self.decoder4 = DecoderBlock(self.e2_out_channels, self.num_encoder_out_channels_start, POOL_DOWNSCALE_FACTOR,dropout_rate=0.1)

        if num_classes == 2:
            self.output_conv = nn.Conv2d(self.num_encoder_out_channels_start, 1, kernel_size=1, stride=1, padding=0)
        else:
            self.output_conv = nn.Conv2d(self.num_encoder_out_channels_start, num_classes, kernel_size=1, stride=1, padding=0)

        if num_classes == 2:
            self.output_activation = nn.Sigmoid()
        else:
            self.output_activation = nn.Softmax(dim=1)

    def forward(self, x):
        x, before_pooling1 = self.encoder1(x)
        
        x, before_pooling2 = self.encoder2(x)
        
        x, before_pooling3 = self.encoder3(x)
        
        x, before_pooling4 = self.encoder4(x)
        
        x = self.final_encoder(x)
        
        a1 = self.attention_gate1(x, before_pooling4)
        
        x = self.decoder1(x, a1)
        
        a2 = self.attention_gate2(x, before_pooling3)
        
        x = self.decoder2(x, a2)
        
        a3 = self.attention_gate3(x, before_pooling2)
        
        x = self.decoder3(x, a3)
        
        a4 = self.attention_gate4(x, before_pooling1)
        
        x = self.decoder4(x, a4)
        
        x = self.output_conv(x)
        
        x = self.output_activation(x)
        
        return x

if __name__ == '__main__':
    # test the model
    image_channels = 3
    image_height = 512
    image_width = 512

    model = AttentionUNetFixed(image_channels, image_height, image_width, num_classes=2)
    x = torch.randn(1, image_channels, image_height, image_width)
    y = model(x)
    print('Model test passed')
    print('Model output shape:', y.shape)
    print('Expected output shape:', (1, 1, image_height, image_width))
    assert y.shape == (1, 1, image_height, image_width)

