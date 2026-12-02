import torch
import torch.nn as nn
import timm


class PoseEstimator(nn.Module):
    """Relative camera motion between two frames: Monodepth2's pose network (Godard et al., 2019).

    The two frames are stacked into one 6-channel image ("early fusion"), so the first conv layers of an ImageNet
    ResNet18 compare them pixel by pixel; that is what makes motions of a few pixels measurable. A small conv decoder
    predicts 6 numbers at every location, which are averaged over the image and scaled by 0.01.

    Input:  (N, 2, 3, H, W) frame pairs in [0, 1], H and W divisible by 32.
    Output: (N, 6) rotation vector (axis * angle, radians) and translation taking points from frame 0's camera to
            frame 1's camera, the format CameraParameters.get_rot_translate expects.
    Monodepth2 trains it with Adam at lr 1e-4.
    """
    def __init__(self):
        super().__init__()
        # timm repeats the pretrained RGB filters for the 6 input channels and scales them by 3/6, like Monodepth2
        self.encoder = timm.create_model("resnet18.tv_in1k", pretrained = True, in_chans = 6, num_classes = 0, global_pool = "")
        cfg = timm.data.resolve_model_data_config(self.encoder)
        self.register_buffer("mean", torch.tensor(cfg["mean"] * 2).view(1, 6, 1, 1)) # same normalization for both frames
        self.register_buffer("std", torch.tensor(cfg["std"] * 2).view(1, 6, 1, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding = 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding = 1), nn.ReLU(),
            nn.Conv2d(256, 6, 1))

    def forward(self, images): # (N, 2, 3, H, W) -> (N, 6)
        x = (images.flatten(1, 2) - self.mean) / self.std # (N, 6, H, W): both frames as one image
        # x0.01 keeps the predicted motion small at the start; Monodepth2 keeps this factor for the whole training
        return 0.01 * self.decoder(self.encoder(x)).mean((2, 3))
