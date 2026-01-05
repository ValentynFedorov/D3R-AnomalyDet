import os
from glob import glob
from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


class MVTecDataset(Dataset):
    """Dataset reader for a single MVTec AD category.

    Expected structure:
        root_dir/
          category/
            train/good/*.png
            test/good/*.png
            test/<defect_type>/*.png
    """

    def __init__(
        self,
        root_dir: str,
        category: str = "hazelnut",
        phase: str = "train",
        img_size: int = 128,
    ) -> None:
        super().__init__()

        assert phase in {"train", "test"}

        self.phase = phase
        self.root_dir = root_dir
        self.category = category

        self.transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.ToTensor(),  # converts to [0,1]
            ]
        )

        if phase == "train":
            # Train only on good images
            pattern = os.path.join(root_dir, category, "train", "good", "*.png")
            self.img_paths = glob(pattern)
        else:
            # Test on all defect types + good
            pattern = os.path.join(root_dir, category, "test", "*", "*.png")
            self.img_paths = glob(pattern)

        self.img_paths.sort()

        if len(self.img_paths) == 0:
            raise RuntimeError(
                f"No images found for phase='{phase}' in '{os.path.join(root_dir, category)}'.\n"
                "Check DATA_ROOT path and that you downloaded and extracted the MVTec category."
            )

        print(f"[MVTecDataset] Found {len(self.img_paths)} images for phase='{phase}' and category='{category}'.")

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.img_paths[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        # Simple label: 0 = good, 1 = defective
        label = 0 if os.sep + "good" + os.sep in path else 1

        return img, label, path


class MVTecDatasetWithGT(Dataset):
    """MVTec AD dataset that also returns ground-truth segmentation masks (for test).

    Train phase:
        - returns all images from train/good with label=0 and a zero mask.
    Test phase:
        - returns all images from test/* with label {0,1}
        - returns the ground truth mask from ground_truth/<defect_type>/<name>_mask.png for defects
        - for good samples, returns a zero mask.

    Returns:
        img:  (3, H, W) float in [0,1]
        label: 0 (good) or 1 (defect)
        mask: (H, W) float in {0,1}
        defect_type: str ('good' or defect name)
        path: str path to image
    """

    def __init__(
        self,
        root_dir: str,
        category: str = "hazelnut",
        phase: str = "train",
        img_size: int = 256,
    ) -> None:
        super().__init__()
        assert phase in {"train", "test"}

        self.phase = phase
        self.root_dir = root_dir
        self.category = category
        self.img_size = img_size

        self.img_transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.ToTensor(),
            ]
        )

        # Nearest-neighbor resize to preserve binary masks.
        self.mask_transform = T.Compose(
            [
                T.Resize((img_size, img_size), interpolation=InterpolationMode.NEAREST),
                T.ToTensor(),
            ]
        )

        if phase == "train":
            pattern = os.path.join(root_dir, category, "train", "good", "*.png")
            self.img_paths = glob(pattern)
        else:
            pattern = os.path.join(root_dir, category, "test", "*", "*.png")
            self.img_paths = glob(pattern)

        self.img_paths.sort()
        if len(self.img_paths) == 0:
            raise RuntimeError(
                f"No images found for phase='{phase}' in '{os.path.join(root_dir, category)}'.\n"
                "Check DATA_ROOT path and that you downloaded and extracted the MVTec category."
            )

        print(
            f"[MVTecDatasetWithGT] Found {len(self.img_paths)} images for phase='{phase}' and category='{category}'."
        )

    def __len__(self) -> int:
        return len(self.img_paths)

    def _mask_path_from_image_path(self, img_path: str) -> str:
        # Example:
        #   .../hazelnut/test/crack/000.png -> .../hazelnut/ground_truth/crack/000_mask.png
        rel = img_path.replace(os.sep + "test" + os.sep, os.sep + "ground_truth" + os.sep)
        base, ext = os.path.splitext(rel)
        return base + "_mask" + ext

    def __getitem__(self, idx: int):
        path = self.img_paths[idx]
        img = Image.open(path).convert("RGB")
        img = self.img_transform(img)

        # defect type is the parent directory of the image: test/<defect_type>/<file>.png
        defect_type = os.path.basename(os.path.dirname(path))
        label = 0 if defect_type == "good" else 1

        if label == 0:
            mask = torch.zeros((self.img_size, self.img_size), dtype=torch.float32)
        else:
            mask_path = self._mask_path_from_image_path(path)
            mask_img = Image.open(mask_path).convert("L")
            mask_t = self.mask_transform(mask_img)  # (1, H, W) in [0,1]
            mask = (mask_t[0] > 0.5).to(torch.float32)

        return img, label, mask, defect_type, path
