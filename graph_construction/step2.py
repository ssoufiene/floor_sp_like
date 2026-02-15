import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion, binary_dilation


def dilate(room_masks,
           erosion_iterations=2,
           dilation_large=20,
           dilation_small=10,
           small_room_threshold=2000,
           visualize=True):
    """
    Process room masks (Erode → Dilate) and visualize each room in a distinct color.
    """
    if isinstance(room_masks, torch.Tensor):
        room_masks = room_masks.detach().cpu().numpy()

    if len(room_masks.shape) == 4:
        room_masks = room_masks.squeeze(1)

    N, H, W = room_masks.shape
    eroded_masks = []
    dilated_masks = []

    if N <= 20:
        colors = plt.cm.get_cmap('tab20', N)(np.arange(N))[:, :3]
    else:
        colors = np.random.rand(N, 3)

    overlay_original = np.zeros((H, W, 3), dtype=np.float32)
    overlay_eroded = np.zeros((H, W, 3), dtype=np.float32)
    overlay_dilated = np.zeros((H, W, 3), dtype=np.float32)

    for i in range(N):
        mask_bool = room_masks[i] > 0.5

        eroded = binary_erosion(mask_bool, iterations=erosion_iterations).astype(np.float32)
        eroded_masks.append(eroded)

        dilation_iter = dilation_small if eroded.sum() < small_room_threshold else dilation_large
        dilated = binary_dilation(eroded, iterations=dilation_iter).astype(np.float32)
        dilated_masks.append(dilated)

        for c in range(3):
            overlay_original[:, :, c] = np.where(mask_bool, colors[i][c], overlay_original[:, :, c])
            overlay_eroded[:, :, c] = np.where(eroded, colors[i][c], overlay_eroded[:, :, c])
            overlay_dilated[:, :, c] = np.where(dilated, colors[i][c], overlay_dilated[:, :, c])

    overlay_original = np.clip(overlay_original, 0, 1)
    overlay_eroded = np.clip(overlay_eroded, 0, 1)
    overlay_dilated = np.clip(overlay_dilated, 0, 1)

    if visualize and N > 0:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(overlay_original)
        axes[0].set_title("Original Masks")
        axes[1].imshow(overlay_eroded)
        axes[1].set_title(f"Eroded Masks (iterations={erosion_iterations})")
        axes[2].imshow(overlay_dilated)
        axes[2].set_title(f"Dilated Masks (small={dilation_small}, large={dilation_large})")
        for ax in axes:
            ax.axis('off')
        plt.suptitle("Effect of Erosion → Dilation on Room Masks", fontsize=14)
        plt.tight_layout()
        plt.show()

    overlays = {
        'original': overlay_original,
        'eroded': overlay_eroded,
        'dilated': overlay_dilated
    }

    return eroded_masks, dilated_masks, overlays