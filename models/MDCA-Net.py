"""
2024.4.10 提出的新方法
① 什么都不加 相当于Unet
② 侧边加入CBAM和跳跃链接
③ 在V3的基础上，从decoder阶段去除每个stage的图进行上采样然后进一步融合
④ decoder改成uperhead
⑤ 再v7的基础上改进下注意力机制
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = '2'
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
from functools import partial
from mmseg.models.decode_heads.uper_head import UPerHead


# 自己提出注意力机制来代替CBAM
# 多尺度注意力机制
class AttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 3), padding=(0, 1), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (3, 1), padding=(1, 0), groups=dim)

        self.conv1_1 = nn.Conv2d(dim, dim, (1, 5), padding=(0, 2), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (5, 1), padding=(2, 0), groups=dim)

        self.conv2_1 = nn.Conv2d(
            dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv2_2 = nn.Conv2d(
            dim, dim, (7, 1), padding=(3, 0), groups=dim)

        self.conv3_1 = nn.Conv2d(
            dim, dim, (1, 9), padding=(0, 4), groups=dim)
        self.conv3_2 = nn.Conv2d(
            dim, dim, (9, 1), padding=(4, 0), groups=dim)

        self.conv4 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)

        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)

        attn_3 = self.conv3_1(attn)
        attn_3 = self.conv3_2(attn_3)
        attn = attn + attn_0 + attn_1 + attn_2 + attn_3

        attn = self.conv4(attn)

        return attn * u


class SpatialAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()
        self.attention_unit = AttentionModule(dim)
        self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        """Forward function."""

        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.act(x)
        x = self.attention_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class Flatten(nn.Module):
    def forward(self, x):
        # 维度的tensor展平成一维,-1 自适应
        return x.view(x.size(0), -1)


# 通道注意力机制，
class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(dim // reduction, dim, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        output = self.sigmoid(max_out + avg_out)
        return output


class MultiScaleAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.channel_atten = ChannelAttention(dim)
        self.spatial_atten = SpatialAttention(dim)
        self.bn = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        # 先通道 后空间
        x = self.bn(x)
        x = self.channel_atten(x)
        x_channel = x + residual

        x_spatial = self.bn(x_channel)
        x_spatial = self.spatial_atten(x_spatial)
        out = residual + x_spatial
        return out


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=2, ),
            nn.BatchNorm2d(64, ),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, stride=2, ),
            nn.BatchNorm2d(96, ),
            nn.GELU(),
        )
        self.conv4x4 = nn.Conv2d(3, 96, kernel_size=4, stride=4)
        # self.conv5x5 = nn.Conv2d(3, 96, kernel_size=3, padding=2, stride=2, dilation=2)
        self.conv1x1 = nn.Conv2d(96 * 2, 96, kernel_size=1)

        self.norm = nn.BatchNorm2d(96)
        self.gelu = nn.GELU()

    def forward(self, x):
        x1 = self.conv3x3(x)  # [2,96,56,56]
        x2 = self.conv4x4(x)  # [2,96,56,56]
        out1 = torch.cat([x1, x2], dim=1)
        out2 = self.conv1x1(out1)  # [2,96,56,56]
        out3 = self.norm(out2)
        out = self.gelu(out3)  # [2,96,56,56]
        return out


class BasicBlock(nn.Module):
    def __init__(self, in_ch=96, drop_path=0., ):
        super().__init__()
        self.in_ch = in_ch
        # 当groups的值等于输入通道数时，这种卷积方式被称为深度可分离卷积。在这种情况下，每个输入通道都有一个与之对应的卷积核，
        # 这些卷积核仅在该通道上进行卷积操作。这种卷积方式通常用于减少计算量和模型参数，同时保持较好的性能。
        # 深度可分离卷积在MobileNet等轻量级网络结构中得到了广泛应用。
        self.dwconv = nn.Conv2d(self.in_ch, self.in_ch, kernel_size=7, padding=3, groups=self.in_ch)
        self.norm = nn.BatchNorm2d(self.in_ch)
        self.pwconv1 = nn.Conv2d(self.in_ch, 4 * self.in_ch,
                                 kernel_size=1)  # pointwise/1x1 convs, implemented with linear layers
        self.pwconv2 = nn.Conv2d(4 * self.in_ch, self.in_ch,
                                 kernel_size=1)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        out = input + self.drop_path(x)
        return out


class proposedV8(nn.Module):
    def __init__(self, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0., out_indices=[0, 1, 2, 3]):
        super().__init__()
        self.downsample_layers = nn.ModuleList()  # stem and 3 intermediate downsampling conv layers
        self.stem = Stem()
        # self.downsample_layers.append(Stem())
        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.BatchNorm2d(dims[i]),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[BasicBlock(in_ch=dims[i], drop_path=dp_rates[cur + j], ) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]
        self.out_indices = out_indices
        norm_layer = partial(nn.BatchNorm2d)
        for i_layer in range(4):
            layer = norm_layer(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        # 注意力机制
        self.conv_cbam1 = nn.Sequential(
            nn.Conv2d(384 * 4, 384, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True)
        )
        self.conv_cbam2 = nn.Sequential(
            nn.Conv2d(192 * 4, 192, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )
        self.conv_cbam3 = nn.Sequential(
            nn.Conv2d(96 * 5, 96, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.cbam0 = MultiScaleAttention(96)
        self.cbam1 = MultiScaleAttention(384)
        self.cbam2 = MultiScaleAttention(192)
        self.cbam3 = MultiScaleAttention(96)
        self.cbam4 = MultiScaleAttention(768)
        self.avg_pool1 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.avg_pool2 = nn.AvgPool2d(1)
        self.avg_pool3 = nn.AdaptiveAvgPool2d(1)
        self.avg_pool4 = nn.AdaptiveAvgPool2d(1)
        self.neck = nn.Conv2d(768 * 2, 768, kernel_size=3, stride=1, padding=1)
        # 上采样
        self.up4 = nn.ConvTranspose2d(768, 384, 3, stride=2, padding=1, output_padding=1)
        self.up3 = nn.ConvTranspose2d(384, 192, 3, stride=2, padding=1, output_padding=1)
        self.up2 = nn.ConvTranspose2d(192, 96, 3, stride=2, padding=1, output_padding=1)
        self.up1 = nn.ConvTranspose2d(96, 256, 3, stride=2, padding=1, output_padding=1)

        # 拼接后的卷积
        self.up_conv4 = DoubleConv(384 * 3, 384)
        self.up_conv3 = DoubleConv(192 * 3, 192)
        self.up_conv2 = DoubleConv(96 * 5, 96, mid_channels=96 * 3)
        self.up_conv1 = DoubleConv(96, 384)

        # 侧边的上下采样来统一尺寸，下采样采用卷积，上采样采用bilinear
        # 首先是下采样
        ## stem()下采样到第二层
        self.down_sample02 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )
        ## stem()下采样到第三层
        self.down_sample03 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
        )
        ## 最上层下采样到和第二层尺寸一样
        self.down_sample1 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )
        ## 最上层下采样到和第三层层尺寸一样
        self.down_sample11 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),

        )
        ## 中间层下采样到和第三层尺寸一样
        self.down_sample2 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
        )

        # 接下来是上采样
        ## 中间层上采样到和第一层尺寸一样
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(192, 96, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        ## 最下层上采样到和第二层尺寸一样
        self.upsample31 = nn.Sequential(
            nn.ConvTranspose2d(384, 192, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )
        ## 最下层上采样到和第一层尺寸一样
        self.upsample32 = nn.Sequential(
            nn.ConvTranspose2d(384, 192, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(192, 96, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )

        self.decode_head = UPerHead(
            in_channels=[96, 192, 384, 768],
            in_index=[0, 1, 2, 3],
            pool_scales=(1, 2, 3, 6),
            channels=512,
            dropout_ratio=0.1,
            num_classes=256,
            norm_cfg=dict(type='BN', requires_grad=True),
            align_corners=False
        )
        self.up_sample = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 2, kernel_size=1, stride=1),
        )

        # 最后的分割头
        self.seg_hed = nn.Sequential(
            nn.ConvTranspose2d(96, 48, kernel_size=3, stride=2, padding=1, dilation=1, output_padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 2, kernel_size=1, stride=1),
        )

    def forward_features(self, x):
        outs = []
        for i in range(4):
            if i == 0:
                x = self.stem(x)
                outs.append(x)
                x = self.stages[0](x)
                if 0 in self.out_indices:
                    norm_layer = getattr(self, f'norm{i}')
                    x_out = norm_layer(x)
                    outs.append(x_out)
            else:
                x = self.downsample_layers[i - 1](x)
                x = self.stages[i](x)
                if i in self.out_indices:
                    norm_layer = getattr(self, f'norm{i}')
                    x_out = norm_layer(x)
                    outs.append(x_out)
        return tuple(outs)

    def forward(self, x):

        x_list = self.forward_features(x)
        outs = []

        # 对stem()和前三个stage的输出合并后进行cbam以及池化融合，从最底层网上开始
        ## 第三层
        x00 = self.down_sample03(x_list[0])
        x11 = self.down_sample11(x_list[1])
        x22 = self.down_sample2(x_list[2])
        x_33 = torch.cat([x_list[3], x11, x22, x00], dim=1)
        # cat之后卷积融合下，再过卷积和注意力机制
        x_33 = self.conv_cbam1(x_33)  # 384,14,14
        x_3 = self.cbam1(x_33)  # cbam后 尺寸不变
        x_333 = self.avg_pool1(x_3)  # [384*3,14,14]全局池化后 尺寸不变

        ## 第二层
        x000 = self.down_sample02(x_list[0])
        x111 = self.down_sample1(x_list[1])
        x_31 = self.upsample31(x_list[3])
        x_222 = torch.cat([x_list[2], x111, x_31, x000], dim=1)
        # cat之后卷积融合下，再过注意力机制
        x_222 = self.conv_cbam2(x_222)  # 192,28,28
        x_222 = self.cbam2(x_222)  # cbam后 尺寸不变
        x_222 = self.avg_pool1(x_222)  # [384*3,14,14]全局池化后 尺寸不变

        ## 第一层
        # stem经过cbam后与stage0cat
        x101 = self.cbam0(x_list[0])
        x_121 = self.upsample2(x_list[2])
        x_131 = self.upsample32(x_list[3])
        x_111 = torch.cat([x_list[0], x_list[1], x_121, x_131, x101], dim=1)
        # cat之后卷积融合下，再过注意力机制
        x_111 = self.conv_cbam3(x_111)  # 384,14,14
        x_111 = self.cbam3(x_111)  # cbam后 尺寸不变
        x_111 = self.avg_pool1(x_111)  # [384*3,14,14]全局池化后 尺寸不变

        # Decoder
        up4 = self.cbam4(x_list[4])
        up4 = torch.cat([x_list[4], up4], dim=1)
        up5 = self.neck(up4)
        up4 = self.up4(up5)  # [B,384,14,14]
        up4 = torch.cat([up4, x_list[3], x_333], dim=1)  # 最底层进行上采样, 融合四种
        up3 = self.up_conv4(up4)  # [B,384,14,14]

        up33 = self.up3(up3)  # [B,192,28,28]
        up33 = torch.cat([up33, x_list[2], x_222], dim=1)  # 最底层进行上采样
        up2 = self.up_conv3(up33)  # [B,192,28,28]

        up22 = self.up2(up2)  # [B,384,14,14]
        up22 = torch.cat([up22, x_list[1], x_111, x_list[0], x101], dim=1)  # 最底层进行上采样
        up1 = self.up_conv2(up22)  # [B,96,56,56]

        outs.append(up1)
        outs.append(up2)
        outs.append(up3)
        outs.append(up5)
        out = self.decode_head(outs)  # [2,256,56,56]
        out = self.up_sample(out)
        out = F.interpolate(out,
                            size=[224, 224],
                            mode='bilinear')
        return out


if __name__ == '__main__':
    model = proposedV8()

    # batchsize % 2==0
    images = torch.rand(size=(2, 3, 224, 224))
    images = images.cuda()
    model.cuda()
    ret1 = model(images)
    # print(model)
    print(ret1.size())
