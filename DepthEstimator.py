import torch
import torch.nn as nn
import timm

class DepthEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("hf-hub:timm/mobilenetv4_conv_medium.e250_r384_in12k", pretrained = True, features_only = True) 
        self.depth_head = DepthUNet()
        cfg = timm.data.resolve_model_data_config(self.encoder)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1,3,1,1))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x, inference: bool): # (B, 3, 224, 224)
        x = (x - self.mean)/self.std
        out = self.encoder(x)
        out = self.depth_head(out)
        total_out, d1, d2, d3, d4 = out
        inv_depth = self.sigmoid(total_out)
        inv_depth = inv_depth * 9.99 + 0.01
        depth = 1/inv_depth
        if (inference):
            return depth
        d1 = 1/(self.sigmoid(d1) * 9.99 + 0.01)
        d2 = 1/(self.sigmoid(d2) * 9.99 + 0.01)
        d3 = 1/(self.sigmoid(d3) * 9.99 + 0.01)
        d4 = 1/(self.sigmoid(d4) * 9.99 + 0.01)
        return (depth, d1, d2, d3, d4)

class DepthUNet(nn.Module):
    def __init__(self): 
        super().__init__()
        self.init_conv = nn.Conv2d(960, 96, 1, 1, 0) # replaces up1_pre 
        self.init_bn = nn.BatchNorm2d(96)
        self.relu = nn.ReLU()
        self.up1_post = ConvBlock(256, 96)

        self.up2_pre = ConvBlock(96, 64)
        self.up2_post = ConvBlock(144, 64)

        self.up3_pre = ConvBlock(64, 32)
        self.up3_post = ConvBlock(80, 32)

        self.up4_pre = ConvBlock(32,16)
        self.up4_post = ConvBlock(48,16)

        self.final_conv = nn.Conv2d(16,1,(3,3),1,1)
        self.l1_int_head = nn.Conv2d(96, 1, (1,1))
        self.l2_int_head = nn.Conv2d(64, 1, (1,1))
        self.l3_int_head = nn.Conv2d(32, 1, (1,1))
        self.l4_int_head = nn.Conv2d(16, 1, (1,1))


#If B = 15 (example) MobileNet outputs these shapes
#torch.Size([15, 32, 112, 112])
#torch.Size([15, 48, 56, 56])
#torch.Size([15, 80, 28, 28])
#torch.Size([15, 160, 14, 14])
#torch.Size([15, 960, 7, 7])
    def forward(self, x): # raw input

        out = self.relu(self.init_bn(self.init_conv(x[-1]))) # (B, 96, 7, 7)
        out = torch.nn.functional.interpolate(out, scale_factor = 2, mode = "bilinear") # (B, 96, 14,14)
        out = torch.cat([x[-2], out], dim = 1) # (B, 256, 14, 14)
        out = self.up1_post(out) # (B, 96, 14, 14)
        d1 = self.l1_int_head(out) # B, 1, 14 ,14

        out = self.up2_pre(out)
        out = torch.nn.functional.interpolate(out, scale_factor = 2.0, mode = "bilinear")
        out = torch.cat([x[-3], out], dim = 1) # B, 144, 28, 28
        out = self.up2_post(out) #B, 64, 28, 28
        d2 = self.l2_int_head(out) # B, 1, 28, 28

        out = self.up3_pre(out) #32, 28, 28
        out = torch.nn.functional.interpolate(out, scale_factor = 2.0, mode = "bilinear") # 32, 56, 56
        out = torch.cat([x[-4], out], dim = 1) # 80, 56, 56
        out = self.up3_post(out) # 32, 56, 56
        d3 = self.l3_int_head(out) # B, 1, 56, 56

        out = self.up4_pre(out) #16, 56, 56
        out = torch.nn.functional.interpolate(out, scale_factor = 2.0, mode = "bilinear") # 16, 112, 112
        out = torch.cat([x[-5], out], dim = 1) #48, 112, 112
        out = self.up4_post(out) # 16, 112, 112
        d4 = self.l4_int_head(out) # B, 1, 112, 112

        out = torch.nn.functional.interpolate(out, scale_factor = 2, mode = "bilinear") # 1, 224, 224
        out = self.final_conv(out) # 1, 112, 112

        return (out, d1, d2, d3, d4)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.conv = nn.Conv2d(cin, cout, (3,3), 1, 1)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

