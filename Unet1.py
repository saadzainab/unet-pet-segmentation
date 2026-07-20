import torch
import torch.nn as nn


#every stage uses this so reusable block is created
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        return self.conv(x) # Return the output of the convolutional layers

#save the feature maps for skip connections.

class EncoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels,
            out_channels
        )

        self.pool = nn.MaxPool2d(2)


    def forward(self, x):

        features = self.conv(x)

        pooled = self.pool(features)

        return features, pooled  # they have to be returned because the features are used for skip connections

class DecoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )


        self.conv = DoubleConv(
            in_channels,
            out_channels
        )


    def forward(self, x, skip):

        x = self.up(x)

        # combine decoder + encoder features
        x = torch.cat(
            [x, skip],
            dim=1
        )

        x = self.conv(x)

        return x



class UNet(nn.Module):

    def __init__(self):
        super().__init__()


        # Encoder
        self.enc1 = EncoderBlock(3,64)
        self.enc2 = EncoderBlock(64,128)
        self.enc3 = EncoderBlock(128,256)
        self.enc4 = EncoderBlock(256,512)


        # Bottleneck
        self.bottleneck = DoubleConv(
            512,
            1024
        )


        # Decoder
        self.dec1 = DecoderBlock(
            1024,
            512
        )

        self.dec2 = DecoderBlock(
            512,
            256
        )

        self.dec3 = DecoderBlock(
            256,
            128
        )

        self.dec4 = DecoderBlock(
            128,
            64
        )


        # Final prediction
        self.final = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )


    def forward(self,x):

        # Encoder

        skip1, x = self.enc1(x)

        skip2, x = self.enc2(x)

        skip3, x = self.enc3(x)

        skip4, x = self.enc4(x)


        # Bottleneck

        x = self.bottleneck(x)


        # Decoder

        x = self.dec1(x, skip4)

        x = self.dec2(x, skip3)

        x = self.dec3(x, skip2)

        x = self.dec4(x, skip1)


        # Output mask

        x = self.final(x)


        return x

