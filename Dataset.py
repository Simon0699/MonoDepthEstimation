import torch 
from torch.utils.data import Dataset
from typing import List
import os

from torchvision.transforms import v2
import torchvision.transforms.functional as TF
from torchvision.io import decode_image, read_file, ImageReadMode
class FrameTriple(Dataset):
    def __init__(self,path_to_data: str):
        paths = [os.path.join(path_to_data, f) for f in os.listdir(path_to_data)]
        self.videos_ = []
        self.len = 0
        self.indices = []
        count = 0
        self.vid_bound = {}
        self.vid_bound[-1] = 0
        for i in paths:
            load = torch.load(i)
            tlen = load.shape[0] - 2
            self.indices += [count] * tlen
            self.vid_bound[count] = self.vid_bound[count - 1] + tlen
            count += 1
            self.videos_.append(load)
            self.len += tlen
        
    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        vid_index = self.indices[idx]
        frame_idx = idx - self.vid_bound[vid_index - 1]
        tens = self.videos_[vid_index][frame_idx: frame_idx + 3] # (3,3,224, 224)
        total_transform =v2.Compose([v2.ToDtype(torch.float32)])
        return (total_transform(tens) / 255.0)


class KittiTriple(Dataset):
    """Frame triples (prev, mid, next) from KITTI raw, using Monodepth2's eigen_zhou split.

    Expects the layout written by download_kitti.py:
        root/splits/eigen_zhou/{train,val}_files.txt
        root/<date>/calib_cam_to_cam.txt
        root/<date>/<drive>_sync/image_02/data/0000000000.png   (or .jpg from preprocess_kitti.py, detected automatically)

    Each item is (frames, K):
        frames: (3, 3, height, width) float in [0, 1], same layout as FrameTriple (index 1 is the target frame)
        K:      (3, 3) float intrinsics for these height x width frames

    Each frame is resized to `height` (aspect ratio kept, so KITTI's 1242x375 becomes ~742x224) and then cut to
    `width` columns, i.e. nearly the full image width. Both must be multiples of 32 for the encoder.
    Training: random horizontal crop position + random horizontal flip. Otherwise: centre crop, no flip.
    K is adjusted for the resize/crop/flip, so it differs per sample.
    """
    def __init__(self, root: str, split: str = "train", cams = ("l",), size = (224, 736), augment: bool = None):
        self.root = root
        self.height, self.width = size
        self.augment = (split == "train") if augment is None else augment
        self.ext = self._detect_ext(root) # ".png" for the raw download, ".jpg" for the preprocess_kitti.py output
        self.Ks = {} # (date, cam) -> full-resolution 3x3 K, read lazily from calib_cam_to_cam.txt

        with open(os.path.join(root, "splits", "eigen_zhou", f"{split}_files.txt")) as f:
            lines = [l.split() for l in f if l.strip()]
        # keep only the cameras asked for ("l" = image_02, "r" = image_03) and triples whose 3 frames are on disk,
        # so a partial download still works
        self.items = []
        for folder, idx, side in lines:
            if side not in cams:
                continue
            idx, cam = int(idx), (2 if side == "l" else 3)
            if all(os.path.exists(self._path(folder, cam, j)) for j in (idx - 1, idx, idx + 1)):
                self.items.append((folder, idx, cam))
        if len(self.items) < len(lines):
            print(f"KittiTriple[{split}]: {len(self.items)} triples ({len(lines) - len(self.items)} skipped: other camera or missing frames)")

    @staticmethod
    def _detect_ext(root):
        for date in sorted(os.listdir(root)):
            date_dir = os.path.join(root, date)
            if date == "splits" or not os.path.isdir(date_dir):
                continue
            for drive in sorted(os.listdir(date_dir)):
                for cam in ("image_02", "image_03"):
                    d = os.path.join(date_dir, drive, cam, "data")
                    if os.path.isdir(d):
                        for name in os.listdir(d):
                            if name.endswith((".png", ".jpg")):
                                return os.path.splitext(name)[1]
        raise FileNotFoundError(f"no KITTI images found under {root}")

    def _path(self, folder, cam, idx):
        return os.path.join(self.root, folder, f"image_0{cam}", "data", f"{idx:010d}{self.ext}")

    def _K(self, date, cam):
        if (date, cam) not in self.Ks:
            with open(os.path.join(self.root, date, "calib_cam_to_cam.txt")) as f:
                for line in f:
                    if line.startswith(f"P_rect_0{cam}:"):
                        self.Ks[(date, cam)] = torch.tensor([float(v) for v in line.split()[1:]]).view(3, 4)[:, :3]
        return self.Ks[(date, cam)].clone()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        folder, idx, cam = self.items[i]
        frames = torch.stack([decode_image(read_file(self._path(folder, cam, j)), mode = ImageReadMode.RGB)
                              for j in (idx - 1, idx, idx + 1)]) # (3, 3, h, w) uint8
        h, w = frames.shape[-2:]

        new_w = w
        if h != self.height: # preprocessed JPEGs are already `height` pixels tall
            new_w = round(w * self.height / h)
            frames = TF.resize(frames, [self.height, new_w], antialias = True)
        sx, sy = new_w / w, self.height / h # equal up to the rounding of new_w
        assert new_w >= self.width, f"image is {new_w} px wide after the resize, narrower than width = {self.width}"

        x0 = torch.randint(0, new_w - self.width + 1, ()).item() if self.augment else (new_w - self.width) // 2
        frames = frames[..., x0:x0 + self.width] # full height, nearly full width

        K = self._K(folder.split("/")[0], cam)
        K[0, 0] *= sx
        K[1, 1] *= sy
        # pixel centres sit at integer coords: a resize by s maps u -> (u + 0.5) * s - 0.5; the crop then shifts u by -x0
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5 - x0
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5

        if self.augment and torch.rand(()) < 0.5:
            frames = frames.flip(-1)
            K[0, 2] = self.width - 1 - K[0, 2]

        return frames.float() / 255.0, K

