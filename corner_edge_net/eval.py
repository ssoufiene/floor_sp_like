import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter


def extract_corners_from_heatmap(heatmap, threshold=0.5, nms_size=5):
    """Extract corner coordinates from heatmap using NMS."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.cpu().numpy()

    if len(heatmap.shape) == 3:
        heatmap = heatmap[0]

    local_max = maximum_filter(heatmap, size=nms_size)
    peaks = (heatmap == local_max) & (heatmap > threshold)

    ys, xs = np.where(peaks)
    return list(zip(xs, ys))


def visualize_and_evaluate(model, test_loader, device, num_samples=5, threshold=0.5):
    """
    Visualization without metrics calculations.
    """
    model.eval()
    model.to(device)

    sample_count = 0

    with torch.no_grad():
        for imgs, corner_gt, edge_gt in test_loader:
            imgs = imgs.to(device)
            edge_gt = edge_gt.to(device)
            corner_gt = corner_gt.to(device)

            corner_logit, edge_logit, edge_pred, corner_pred = model(imgs)

            if sample_count < num_samples:
                for i in range(min(imgs.size(0), num_samples - sample_count)):
                    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

                    img_np = imgs[i, 0].cpu().numpy()

                    axes[0, 0].imshow(img_np, cmap='gray')
                    axes[0, 0].set_title("Input Density")
                    axes[0, 0].axis("off")

                    axes[0, 1].imshow(edge_gt[i, 0].cpu(), cmap='hot')
                    axes[0, 1].set_title("GT Edge (existence)")
                    axes[0, 1].axis("off")

                    axes[0, 2].imshow(edge_pred[i, 0].cpu(), cmap='hot')
                    axes[0, 2].set_title("Pred Edge (heatmap)")
                    axes[0, 2].axis("off")

                    axes[0, 3].imshow(img_np, cmap='gray', alpha=0.7)
                    edge_overlay = (edge_pred[i, 0].cpu() > threshold).float()
                    axes[0, 3].imshow(edge_overlay, cmap='Reds', alpha=0.5)
                    axes[0, 3].set_title("Edge Overlay")
                    axes[0, 3].axis("off")

                    axes[1, 0].imshow(corner_gt[i, 0].cpu(), cmap='Blues')
                    axes[1, 0].set_title("GT Corner (existence)")
                    axes[1, 0].axis("off")

                    axes[1, 1].imshow(corner_pred[i, 0].cpu(), cmap='Blues')
                    axes[1, 1].set_title("Pred Corner (heatmap)")
                    axes[1, 1].axis("off")

                    axes[1, 2].imshow(img_np, cmap='gray', alpha=0.7)
                    corner_overlay = (corner_pred[i, 0].cpu() > threshold).float()
                    axes[1, 2].imshow(corner_overlay, cmap='Greens', alpha=0.5)
                    axes[1, 2].set_title("Corner Overlay")
                    axes[1, 2].axis("off")

                    axes[1, 3].imshow(img_np, cmap='gray')
                    pred_corners = extract_corners_from_heatmap(corner_pred[i], threshold)
                    gt_corners = extract_corners_from_heatmap(corner_gt[i], threshold)

                    for (x, y) in gt_corners:
                        axes[1, 3].scatter(x, y, c='blue', s=60, marker='o', label='GT' if (x,y)==gt_corners[0] else '')
                    for (x, y) in pred_corners:
                        axes[1, 3].scatter(x, y, c='red', s=40, marker='x', label='Pred' if (x,y)==pred_corners[0] else '')

                    axes[1, 3].set_title(f"Corners: {len(pred_corners)} pred, {len(gt_corners)} GT")
                    axes[1, 3].axis("off")

                    plt.tight_layout()
                    plt.show()

                    sample_count += 1