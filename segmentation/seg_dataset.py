import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from utils import extract_faces, remove_outer_face, rooms_to_maskrcnn_targets

invalid_scenes_ids = [
    76, 183, 335, 491, 663, 681, 703, 728, 865, 936, 985, 986, 1009, 1104,
    1155, 1221, 1282, 1365, 1378, 1635, 1745, 1772, 1774, 1816, 1866, 2037,
    2076, 2274, 2334, 2357, 2580, 2665, 2706, 2713, 2771, 2868, 3156, 3192,
    3198, 3261, 3271, 3276, 3296, 3342, 3387, 3398, 3466, 3496
]


class mask_rcnn_dataset(Dataset):
    """
    Loads the Structured3D dataset entirely into RAM.
    Precomputes images and targets in memory at init.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        self._load_and_precompute()

    def _is_annotation_empty(self, annot_path):
        try:
            annotations = np.load(annot_path, allow_pickle=True).item()
            return not bool(annotations)
        except Exception:
            return True

    def _load_and_precompute(self):
        scene_dirs = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        for scene_dir in tqdm(scene_dirs, desc="Loading and precomputing"):
            try:
                scene_id = int(scene_dir.split("_")[-1].lstrip("0") or "0")
            except ValueError:
                continue
            if scene_id in invalid_scenes_ids:
                continue

            scene_path = os.path.join(self.root_dir, scene_dir)
            density_path = os.path.join(scene_path, "density.png")
            normals_path = os.path.join(scene_path, "normals.png")
            annot_path = os.path.join(scene_path, "annot.npy")

            if not (os.path.exists(density_path) and os.path.exists(normals_path) and os.path.exists(annot_path)):
                continue
            if self._is_annotation_empty(annot_path):
                continue

            density = np.array(Image.open(density_path), dtype=np.float32) / 255.0
            normals = np.array(Image.open(normals_path), dtype=np.float32) / 255.0
            image_array = np.concatenate([density[..., None], normals], axis=2)
            H, W = image_array.shape[:2]

            annotations = np.load(annot_path, allow_pickle=True).item()
            all_faces = extract_faces(annotations)
            rooms = remove_outer_face(all_faces)

            target_dict = rooms_to_maskrcnn_targets(rooms, H, W, num_classes=22)
            target = {
                "masks": torch.tensor(target_dict["masks"], dtype=torch.uint8),
                "boxes": torch.tensor(target_dict["boxes"], dtype=torch.float32),
                "labels": torch.tensor(target_dict["labels"], dtype=torch.int64)
            }

            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
            if self.transform:
                image_tensor = self.transform(image_tensor)

            self.samples.append((image_tensor, target, scene_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]