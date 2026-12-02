import torch
import torch.nn as nn
import timm


class PoseEstimator(nn.Module):
    """Relative camera motion between two frames, as in Monodepth2's pose network (Godard et al., 2019).

    The two frames are stacked into one 6-channel image ("early fusion"), so the first conv layers of an ImageNet
    ResNet18 compare them pixel by pixel; that is what makes motions of a few pixels measurable. A small conv decoder
    predicts 6 numbers at every location, which are averaged over the image and scaled by 0.01.

    Input:  (N, 2, 3, H, W) frame pairs in [0, 1], H and W divisible by 32.
    Output: (N, 6) rotation vector (axis * angle, radians) and translation taking points from frame 0's camera to
            frame 1's camera, the format CameraParameters.get_rot_translate expects.

    lr_scale: training.ipynb trains the pose parameters at lr 1e-3, and Monodepth2 trains this network at 1e-4. Every
    conv stores its weights divided by lr_scale and multiplies them back in forward (ScaledConv2d). The network
    computes the same function, but Adam's steps (about lr per weight, whatever the gradient's size) land on the stored
    values, so the weights actually used move lr_scale times as far: lr 1e-3 behaves like 1e-4. If you give the pose
    parameters lr 1e-4 directly, use lr_scale = 1.
    """
    def __init__(self, num_layers: int = 3, lr_scale: float = 0.1): # num_layers is unused (it set the old DINO head's depth); kept so PoseEstimator(3) works
        super().__init__()
        # timm repeats the pretrained RGB filters for the 6 input channels and scales them by 3/6, like Monodepth2
        self.encoder = timm.create_model("resnet18.tv_in1k", pretrained = True, in_chans = 6, num_classes = 0, global_pool = "")
        cfg = timm.data.resolve_model_data_config(self.encoder)
        assert len(cfg["mean"]) == 3
        self.register_buffer("mean", torch.tensor(cfg["mean"] * 2).view(1, 6, 1, 1)) # same normalization for both frames
        self.register_buffer("std", torch.tensor(cfg["std"] * 2).view(1, 6, 1, 1))

        self.squeeze = nn.Sequential(nn.Conv2d(512, 256, 1), nn.ReLU())
        self.pose_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding = 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding = 1), nn.ReLU(),
            nn.Conv2d(256, 6, 1))
        for module in (self.encoder, self.squeeze, self.pose_head):
            _use_scaled_convs(module, lr_scale)

    def forward(self, images): # (N, 2, 3, H, W) -> (N, 6)
        x = (images.flatten(1, 2) - self.mean) / self.std  # (N, 6, H, W): both frames as one image
        out = self.pose_head(self.squeeze(self.encoder(x))) # (N, 6, H/32, W/32)
        return 0.01 * out.mean((2, 3)) # keeps the motion small at the start; Monodepth2 keeps this factor throughout

    # training.ipynb was written for the old DINO-based model and refers to its submodules by name.
    # These aliases keep it working unchanged:
    #   pose_estimator.dino.compile(...)                    -> compiles the ResNet18 encoder
    #   dim_reduce + final_mlp + layers -> optimizer group  -> together they hold every parameter exactly once
    @property
    def dino(self):
        return self.encoder

    @property
    def layers(self):
        return self.encoder

    @property
    def dim_reduce(self):
        return self.squeeze

    @property
    def final_mlp(self):
        return self.pose_head


class ScaledConv2d(nn.Conv2d):
    """Conv2d that stores weight / scale and bias / scale and multiplies them by scale in forward.
    It computes the same function as the conv it replaces, but under Adam it trains at scale * lr (see PoseEstimator)."""
    def __init__(self, conv: nn.Conv2d, scale: float):
        super().__init__(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                         conv.dilation, conv.groups, conv.bias is not None, conv.padding_mode)
        self.scale = scale
        with torch.no_grad():
            self.weight.copy_(conv.weight / scale)
            if conv.bias is not None:
                self.bias.copy_(conv.bias / scale)

    def forward(self, x):
        return self._conv_forward(x, self.weight * self.scale, None if self.bias is None else self.bias * self.scale)


def _use_scaled_convs(module: nn.Module, scale: float):
    for name, child in module.named_children():
        if type(child) is nn.Conv2d:
            setattr(module, name, ScaledConv2d(child, scale))
        else:
            assert not isinstance(child, nn.Conv2d), f"unsupported conv type {type(child).__name__}"
            _use_scaled_convs(child, scale)
