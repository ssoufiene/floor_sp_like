import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from utils import extract_faces, remove_outer_face, build_edge_and_corner_maps_floor

invalid_scenes_ids = [
    76, 183, 335, 491, 663, 681, 703, 728, 865, 936, 985, 986, 1009, 1104,
    1155, 1221, 1282, 1365, 1378, 1635, 1745, 1772, 1774, 1816, 1866, 2037,
    2076, 2274, 2334, 2357, 2580, 2665, 2706, 2713, 2771, 2868, 3156, 3192,
    3198, 3261, 3271, 3276, 3296, 3342, 3387, 3398, 3466, 3496
]


class edge_corner_dataset(Dataset):
    """
    Optimized dataset - stores everything as tensors from the start.
    """

    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.images = []
        self.corner_maps = []
        self.edge_maps = []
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
            image_array = np.concatenate([density[..., None], normals.mean(axis=2, keepdims=True)], axis=2)
            H, W = image_array.shape[:2]

            if H == 0 or W == 0:
                continue

            annotations = np.load(annot_path, allow_pickle=True).item()
            all_faces = extract_faces(annotations)
            rooms = remove_outer_face(all_faces)
            edge_map, corner_map = build_edge_and_corner_maps_floor(rooms, im_size=256)

            image_tensor = torch.from_numpy(
                image_array.transpose(2, 0, 1).copy()
            ).float()

            corner_tensor = torch.from_numpy(corner_map).float()
            edge_tensor = torch.from_numpy(edge_map).float()

            self.images.append(image_tensor)
            self.corner_maps.append(corner_tensor)
            self.edge_maps.append(edge_tensor)

        print(f"Loaded {len(self.images)} samples")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.corner_maps[idx], self.edge_maps[idx]