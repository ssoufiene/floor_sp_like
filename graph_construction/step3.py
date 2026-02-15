import numpy as np
import torch
import matplotlib.pyplot as plt


def step3_associate_corners(corners, dilated_masks,
                            visualize=True, density_img=None):
    """Check which corners fall inside each dilated mask."""
    
    H, W = dilated_masks[0].shape
    room_corners = [[] for _ in range(len(dilated_masks))]

    for corner in corners:
        x, y = corner['corner']
        if not (0 <= x < W and 0 <= y < H):
            continue
        for room_idx, dilated_mask in enumerate(dilated_masks):
            if dilated_mask[y, x] > 0.5:
                room_corners[room_idx].append(corner)

    

    associated = set()
    for rc in room_corners:
        for c in rc:
            associated.add(c['corner'])
    orphans = [c for c in corners if c['corner'] not in associated]

    if visualize:
        total_rooms = len(dilated_masks)
        ncols = min(5, total_rooms + 1)
        nrows = (total_rooms + 1 + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
        axes = axes.flatten()
        colors = plt.cm.tab10(np.linspace(0, 1, max(total_rooms, 1)))

        if density_img is not None:
            if isinstance(density_img, torch.Tensor):
                density_img = density_img.cpu().numpy()
            axes[0].imshow(density_img, cmap='gray')
        else:
            axes[0].imshow(np.zeros((H, W)), cmap='gray')

        for room_idx, rc in enumerate(room_corners):
            for c in rc:
                x, y = c['corner']
                axes[0].scatter(x, y, c=[colors[room_idx]], s=50)
        for c in orphans:
            x, y = c['corner']
            axes[0].scatter(x, y, c='white', s=50, marker='x', edgecolors='red')
        axes[0].set_title("All Corners")
        axes[0].axis('off')

        for i, dilated_mask in enumerate(dilated_masks):
            axes[i+1].imshow(dilated_mask, cmap='Blues', alpha=0.3)
            for c in room_corners[i]:
                x, y = c['corner']
                axes[i+1].scatter(x, y, c='red', s=80)
            axes[i+1].set_title(f"Room {i}: {len(room_corners[i])} corners")
            axes[i+1].axis('off')

        for j in range(len(dilated_masks)+1, len(axes)):
            axes[j].axis('off')

        plt.suptitle("STEP 3: Corner Association", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return room_corners