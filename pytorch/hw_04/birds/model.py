"""U-Net: энкодер ResNet из torchvision (предобучен на ImageNet), декодер свой и учится с нуля."""
import torch
import torchvision
from torch import nn

ENCODER_CHANNELS = {
    "resnet18": (64, 64, 128, 256, 512),
    "resnet34": (64, 64, 128, 256, 512),
    "resnet50": (64, 256, 512, 1024, 2048),
    "resnet101": (64, 256, 512, 1024, 2048),
}


def conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Увеличение карты вдвое, склейка с признаками энкодера того же разрешения, две свёртки."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(conv_bn_relu(in_channels + skip_channels, out_channels),
                                  conv_bn_relu(out_channels, out_channels))

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Вход: батч картинок со стороной, кратной 32. Выход: логиты того же разрешения, по каналу на уровень маски."""

    def __init__(self, encoder="resnet34", pretrained=True, decoder_channels=(256, 128, 64, 32, 16), out_channels=3):
        super().__init__()
        net = getattr(torchvision.models, encoder)(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # 1/2
        self.pool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        c0, c1, c2, c3, c4 = ENCODER_CHANNELS[encoder]
        d = list(decoder_channels)
        self.up1 = UpBlock(c4, c3, d[0])  # 1/32 -> 1/16
        self.up2 = UpBlock(d[0], c2, d[1])  # -> 1/8
        self.up3 = UpBlock(d[1], c1, d[2])  # -> 1/4
        self.up4 = UpBlock(d[2], c0, d[3])  # -> 1/2
        self.up5 = UpBlock(d[3], 0, d[4])  # -> 1/1, на этом разрешении признаков энкодера нет
        self.head = nn.Conv2d(d[4], out_channels, 1)

    def encoder_parameters(self):
        for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from module.parameters()

    def decoder_parameters(self):
        for module in (self.up1, self.up2, self.up3, self.up4, self.up5, self.head):
            yield from module.parameters()

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        x = self.up1(s4, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        x = self.up4(x, s0)
        x = self.up5(x)
        return self.head(x)


def build_model(cfg):
    return UNet(encoder=cfg.model.encoder, pretrained=cfg.model.pretrained,
                decoder_channels=cfg.model.decoder_channels, out_channels=len(cfg.data.levels))
