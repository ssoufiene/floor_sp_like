import matplotlib.pyplot as plt 
import numpy as np 
import torch

def step4_extract_room_edges(edge_pred, dilated_masks, visualize=True):
    """STEP 4: Mask global edge map with each room's dilated mask."""
    

    if isinstance(edge_pred, torch.Tensor):
        edge_pred = edge_pred.detach().cpu().numpy()

    edge_existence = edge_pred[0]>0.7
    room_edge_maps = []

    for room_idx, dilated_mask in enumerate(dilated_masks):
        room_edge = edge_existence * dilated_mask
        room_edge_maps.append(room_edge)

    if visualize:
        n = len(dilated_masks)
        fig, axes = plt.subplots(1, n + 1, figsize=(4*(n+1), 4))

        axes[0].imshow(edge_existence[0], cmap='hot')
        axes[0].set_title("Global Edge Map")
        axes[0].axis('off')

        for i in range(n):
            axes[i+1].imshow(room_edge_maps[i][0], cmap='hot')
            axes[i+1].set_title(f"Room {i} Edges")
            axes[i+1].axis('off')

        plt.suptitle("STEP 4: Room Edge Maps", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return np.array(room_edge_maps)

