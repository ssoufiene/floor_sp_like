import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import binary_erosion
from torchvision.ops import box_iou

device = 'cuda'


def soft_nms_pytorch(dets, scores, sigma=0.5, thresh=0.04, iou_threshold=0.3):
    """
    Soft-NMS implementation.
    dets: (N, 4) tensor of boxes
    scores: (N,) tensor of scores
    sigma: Gaussian decay parameter
    thresh: final score threshold to discard boxes
    iou_threshold: overlap threshold to start decaying
    """
    v = scores.clone()
    b = dets.clone()

    indices = torch.arange(len(v)).to(v.device)
    processed_indices = []

    while v.numel() > 0:
        idx = torch.argmax(v)
        processed_indices.append(indices[idx].item())

        best_box = b[idx].unsqueeze(0)
        ious = box_iou(best_box, b).squeeze(0)

        decay = torch.exp(-(ious**2) / sigma)
        v = v * decay

        keep = torch.ones(len(v), dtype=torch.bool, device=v.device)
        keep[idx] = False

        keep = keep & (v > thresh)

        v = v[keep]
        b = b[keep]
        indices = indices[keep]

    return processed_indices


def visualize_predictions(model, data_loader, device, num_samples=5, figsize=(20, 10)):
    """
    Visualize Mask R-CNN predictions and compute mAP on the whole dataset with eroded masks.
    """
    model.eval()
    model.to(device)

    sample_count = 0

    with torch.no_grad():
        for images, targets, scene_id in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            for img, output, target in zip(images, outputs, targets):
                if sample_count >= num_samples:
                    break

                img_np = img.cpu().permute(1, 2, 0).numpy()
                if img_np.shape[2] == 4:
                    img_np = img_np[:, :, 0]

                if img_np.max() > 1:
                    img_np = img_np / 255.0
                boxes_tensor = output['boxes']
                scores_tensor = output['scores']

                keep_idx = soft_nms_pytorch(boxes_tensor, scores_tensor, sigma=0.5, iou_threshold=0.3)

                boxes = boxes_tensor[keep_idx].cpu().numpy()
                masks = output['masks'][keep_idx].cpu().numpy()
                scores = scores_tensor[keep_idx].cpu().numpy()
                labels = output['labels'][keep_idx].cpu().numpy()

                num_instances = len(masks)
                print(len(masks))
                colors = [(random.random(), random.random(), random.random()) for _ in range(num_instances)]

                fig, axes = plt.subplots(1, 5, figsize=figsize)

                axes[0].imshow(img_np, cmap='viridis')
                axes[0].set_title('Original Density')
                axes[0].axis('off')

                axes[1].imshow(img_np, cmap='viridis')
                axes[1].set_title('GT Boxes')
                axes[1].axis('off')
                gt_boxes = target['boxes'].cpu().numpy()
                for i, box in enumerate(gt_boxes):
                    x1, y1, x2, y2 = box
                    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                             linewidth=2, edgecolor=colors[i], facecolor='none')
                    axes[1].add_patch(rect)

                axes[2].imshow(img_np, cmap='viridis')
                axes[2].set_title('Predicted Boxes')
                axes[2].axis('off')
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = box
                    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                             linewidth=2, edgecolor=colors[i], facecolor='none')
                    axes[2].add_patch(rect)
                    axes[2].text(x1, y1-5, f"{scores[i]:.2f}", color='white',
                                 fontsize=9, fontweight='bold',
                                 bbox=dict(facecolor=colors[i], alpha=0.7, boxstyle='round,pad=0.3'))

                axes[3].set_title('Predicted Masks')
                axes[3].axis('off')
                if len(masks) > 0:
                    mask_composite = np.zeros((*masks[0].shape[1:], 3))
                    for i, mask in enumerate(masks):
                        mask_bool = mask[0] > 0.5
                        mask_eroded = binary_erosion(mask_bool, structure=np.ones((3, 3)), iterations=2)
                        for c in range(3):
                            mask_composite[:, :, c] = np.where(mask_eroded, colors[i][c], mask_composite[:, :, c])
                    mask_composite = np.clip(mask_composite, 0, 1)
                    axes[3].imshow(mask_composite)
                else:
                    axes[3].imshow(np.zeros((*img_np.shape, 3)))

                axes[4].set_title('GT Masks')
                axes[4].axis('off')
                gt_masks = target['masks'].cpu().numpy()
                print(len(gt_masks))
                if len(gt_masks) > 0:
                    mask_composite = np.zeros((*gt_masks[0].shape, 3))
                    for i, mask in enumerate(gt_masks):
                        mask_bool = mask > 0.5
                        for c in range(3):
                            mask_composite[:, :, c] += mask_bool.astype(float) * colors[i][c]
                    mask_composite = np.clip(mask_composite, 0, 1)
                    axes[4].imshow(mask_composite)
                else:
                    axes[4].imshow(np.zeros((*img_np.shape, 3)))

                plt.tight_layout()
                plt.show()
                sample_count += 1