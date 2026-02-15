import numpy as np
import torch 
import matplotlib.pyplot as plt 
def get_direction_histogram(edge_pred, mask=None, num_bins=36):
    """Compute direction histogram from edge predictions."""
    if isinstance(edge_pred, torch.Tensor):
        edge_pred = edge_pred.cpu().numpy()

    # Handle batch dimension if present
    if edge_pred.ndim == 4:
        edge_pred = edge_pred[0]  

    existence = edge_pred[0]      # (H, W)
    directions = edge_pred[1:]    # (36, H, W)

    if mask is not None:
        existence = existence * mask

    edge_ys, edge_xs = np.where(existence > 0.5)

    histogram = {i: 0 for i in range(num_bins)}

    for y, x in zip(edge_ys, edge_xs):
        dir_values = directions[:, y, x]
        top_2 = np.argsort(dir_values)[-2:]
        for d in top_2:
            histogram[int(d)] += 1

    return histogram


def step5_compute_histograms(edge_pred, dilated_masks, visualize=True):
    """STEP 5: Compute dominant edge directions per room."""
    

    if isinstance(edge_pred, torch.Tensor):
        edge_pred = edge_pred.detach().cpu().numpy()

    # Handle batch dimension
    if edge_pred.ndim == 4:
        edge_pred = edge_pred[0]

    room_histograms = []

    for room_idx, mask in enumerate(dilated_masks):
        hist = get_direction_histogram(edge_pred, mask=mask)
        room_histograms.append(hist)

        top_dirs = sorted(hist.items(), key=lambda x: x[1], reverse=True)[:2]
        
    if visualize:
        n = min(len(dilated_masks), 4)
        fig, axes = plt.subplots(1, n, figsize=(4*n, 3))
        if n == 1:
            axes = [axes]

        for i in range(n):
            angles = [k * 10 for k in room_histograms[i].keys()]
            counts = list(room_histograms[i].values())
            axes[i].bar(angles, counts, width=8, color='steelblue')
            axes[i].set_title(f"Room {i}")
            axes[i].set_xlabel("Direction (°)")

        plt.suptitle("STEP 5: Direction Histograms", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return room_histograms
