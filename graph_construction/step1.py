import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter


def step1_vectorize_corners(corner_pred, threshold=0.5, nms_radius=5,
                            visualize=True, density_img=None):
    """
    Extract corners using NMS + threshold + min_distance filtering.
    """
    
    if isinstance(corner_pred, torch.Tensor):
        corner_pred = corner_pred.detach().cpu().numpy()
    corner_pred = corner_pred[0]

    corner_existence = corner_pred[0]
    direction_maps = corner_pred[1:]
    H, W = corner_existence.shape

    corner_mask = corner_existence > threshold

    local_max = maximum_filter(corner_existence, size=nms_radius*2+1)
    corner_mask = corner_mask & (corner_existence == local_max)

    corner_ys, corner_xs = np.where(corner_mask)
    confidences = corner_existence[corner_ys, corner_xs]

    sorted_indices = np.argsort(confidences)[::-1]
    corner_ys = corner_ys[sorted_indices]
    corner_xs = corner_xs[sorted_indices]

    corners = []

    for y, x in zip(corner_ys, corner_xs):
        dir_confidences = direction_maps[:, y, x]
        top_dirs = np.argsort(dir_confidences)[-2:]
        edge_dirs = [d for d in top_dirs if dir_confidences[d] > 0.3]

        corners.append({
            'corner': (int(x), int(y)),
            'edge_dirs': edge_dirs,
            'corner_conf': float(corner_existence[y, x]),
            'binning': {
                'directions': edge_dirs,
                'confidences': [float(dir_confidences[d]) for d in edge_dirs]
            }
        })

    if corners:
        confs = [c['corner_conf'] for c in corners]

    if visualize:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(corner_existence, cmap='hot')
        axes[0].set_title("Corner Heatmap")
        axes[0].axis('off')

        axes[1].imshow(corner_existence > threshold, cmap='gray')
        axes[1].set_title(f"Thresholded (>{threshold})")
        axes[1].axis('off')

        nms_mask = (corner_existence > threshold) & (corner_existence == local_max)
        axes[2].imshow(corner_existence, cmap='hot', alpha=0.5)
        nms_ys, nms_xs = np.where(nms_mask)
        axes[2].scatter(nms_xs, nms_ys, c='cyan', s=30, marker='o')
        axes[2].set_title(f"After NMS ({nms_mask.sum()} points)")
        axes[2].axis('off')

        axes[3].imshow(corner_existence, cmap='hot')
        for idx, c in enumerate(corners):
            x, y = c['corner']
            axes[3].scatter(x, y, c='cyan', s=100, marker='o', edgecolors='white', linewidths=2)
            axes[3].annotate(f'{idx}', (x+3, y+3), color='white', fontsize=10, fontweight='bold')
        axes[3].set_title(f"Final Corners ({len(corners)})")
        axes[3].axis('off')

        plt.suptitle("STEP 1: Corner Vectorization", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return corners