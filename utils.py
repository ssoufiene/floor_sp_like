import numpy as np
import torch
import cv2
import random
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

import numpy as np
import torch
import cv2
import random
import matplotlib.pyplot as plt
from PIL import Image
# -----------------------------
import cv2
import numpy as np
import random 
# -----------------------------
# Visualization helpers
# -----------------------------
def visualize_bboxes(image, target):
    """
    Visualize only bounding boxes on the density image (image[0]).
    Returns the image for display.
    """
    # Convert image to numpy if it's a tensor
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()

    # Handle PyTorch format (C, H, W) -> convert to (H, W, C)
    if len(image.shape) == 3:
        if image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]:
            image = np.transpose(image, (1, 2, 0))

    # Use only the density channel (first channel)
    if len(image.shape) == 3 and image.shape[2] == 4:
        density = image[:, :, 0]
    else:
        density = image[:, :, 0] if len(image.shape) == 3 else image

    # Convert to 3-channel for visualization
    img_vis = cv2.cvtColor(density, cv2.COLOR_GRAY2BGR)

    # Normalize to 0-255 if needed
    if img_vis.max() <= 1.0:
        img_vis = (img_vis * 255).astype(np.uint8)
    else:
        img_vis = img_vis.astype(np.uint8)

    # Draw bounding boxes
    for i in range(len(target['boxes'])):
        box = target['boxes'][i].numpy().astype(int) if isinstance(target['boxes'][i], torch.Tensor) else target['boxes'][i].astype(int)

        # Draw box with green color
        cv2.rectangle(img_vis, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)

    return img_vis


def visualize_instance_segmentation(image, target):
    """
    Cool instance segmentation visualization with colored masks and white contours.
    Uses only the density image (image[0]).
    Returns the image for display.
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()

    if len(image.shape) == 3:
        if image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]:
            image = np.transpose(image, (1, 2, 0))

    if len(image.shape) == 3 and image.shape[2] == 4:
        density = image[:, :, 0]
    else:
        density = image[:, :, 0] if len(image.shape) == 3 else image

    img_vis = cv2.cvtColor(density, cv2.COLOR_GRAY2BGR)

    if img_vis.max() <= 1.0:
        img_vis = (img_vis * 255).astype(np.uint8)
    else:
        img_vis = img_vis.astype(np.uint8)

    H, W = img_vis.shape[:2]

    num_masks = len(target['masks'])
    colors = []
    for i in range(num_masks):
        hue = i / max(num_masks, 1)
        rgb = hsv_to_rgb([hue, 0.8, 0.9])
        colors.append((np.array(rgb) * 255).astype(np.uint8))


    mask_overlay = np.zeros_like(img_vis, dtype=np.float32)

    for i in range(len(target['masks'])):
        mask = target['masks'][i].numpy() if isinstance(target['masks'][i], torch.Tensor) else target['masks'][i]

        color_rgb = colors[i]

        mask_overlay[mask > 0] = color_rgb

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_vis, contours, -1, (255, 255, 255), 3)

    result = cv2.addWeighted(img_vis, 0.7, mask_overlay.astype(np.uint8), 0.3, 0)

    return result


def normalize(p):
    """Convert to float tuple."""
    return (float(p[0]), float(p[1]))

def angle(a, b):
    """Angle from point a to b."""
    return math.atan2(b[1] - a[1], b[0] - a[0])


# -----------------------------
#   FACE TRACING ALGORITHM
# -----------------------------
def extract_faces(graph_dict):
    """Extract all closed faces (rooms) in planar graph."""

    # Normalize graph
    G = {normalize(k): [normalize(n) for n in v] for k, v in graph_dict.items()}

    # Build directed edges
    directed_edges = [(u, v) for u in G for v in G[u]]

    # Sort neighbors by angle
    neighbor_order = {}
    for u in G:
        angs = [(v, angle(u, v)) for v in G[u]]
        angs_sorted = sorted(angs, key=lambda x: x[1])
        neighbor_order[u] = [v for v,_ in angs_sorted]

    # Compute next edge (rightmost turn)
    def next_edge(prev, curr):
        neigh = neighbor_order[curr]
        i = neigh.index(prev)
        return curr, neigh[(i - 1) % len(neigh)]

    # Traverse all faces
    visited = set()
    faces = []

    for u, v in directed_edges:
        if (u, v) in visited:
            continue

        face = []
        start = (u, v)
        curr_u, curr_v = u, v

        while True:
            visited.add((curr_u, curr_v))
            face.append(curr_u)

            curr_u, curr_v = next_edge(curr_u, curr_v)

            if (curr_u, curr_v) == start:
                break

        if len(face) > 2:
            faces.append(face)

    return faces


# -----------------------------
#   EXTRACT INTERIOR ROOMS
# -----------------------------
def remove_outer_face(faces):
    """Remove the largest-area polygon (outer boundary)."""
    areas = []
    for face in faces:
        pts = np.array(face)
        x = pts[:,0]; y = pts[:,1]
        area = 0.5 * abs(np.dot(x, np.roll(y,1)) - np.dot(y, np.roll(x,1)))
        areas.append(area)

    outer_idx = np.argmax(areas)
    interior = [f for i,f in enumerate(faces) if i != outer_idx]
    return interior


# -----------------------------
#   VISUALIZATION
# -----------------------------
def draw_faces(faces, title="Detected Rooms"):
    plt.figure(figsize=(7,7))
    colors = plt.cm.tab20(np.linspace(0,1,len(faces)))

    for i, face in enumerate(faces):
        pts = np.array(face)
        col = colors[i]
        plt.fill(pts[:,0], pts[:,1], color=col, alpha=0.4)
        plt.plot(pts[:,0], pts[:,1], color=col, linewidth=2)

    plt.gca().invert_yaxis()
    plt.gca().set_aspect("equal")
    plt.title(title)
    plt.show()

import numpy as np
import cv2
import math
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

# -------------------------
# Utility functions
# -------------------------

def draw_line(edge_map, p1, p2, thickness=1):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    cv2.line(edge_map, (x1, y1), (x2, y2), 255, thickness)

def disk(k):
    ax = np.arange(-k//2 + 1., k//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    return (np.sqrt(xx**2 + yy**2) <= (k-1)/2).astype(np.float32)

def compute_bin_idx(vec, num_bins=36):
    """Compute directional bin index from vector."""
    if vec[0] == 0 and vec[1] == 0:
        return None
    cos = vec[0] / np.sqrt(vec[0]**2 + vec[1]**2)
    cos = np.clip(cos, -1, 1)
    theta = math.acos(cos)
    if vec[1] < 0:
        theta = 2 * np.pi - theta
    bin_idx = int(round(theta / (2 * np.pi / num_bins))) % num_bins
    return bin_idx

# -------------------------
# Main: Build edge + corner maps
# -------------------------

def build_edge_and_corner_maps_floor(rooms, im_size=256, num_bins=36):
    H, W = im_size, im_size

    edge_map = np.zeros((1+num_bins, H, W), dtype=np.float32)  # 0: existence, 1-num_bins: directions
    corner_map = np.zeros((1+num_bins, H, W), dtype=np.float32)

    neighbor_kernel = disk(3)  # smoothing

    for room in rooms:
        pts = np.array(room).astype(float)

        # draw edges & fill edge directional bins
        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[(i+1)%len(pts)]
            draw_line(edge_map[0], p1, p2, thickness=1)

            vec = (p2[0]-p1[0], -(p2[1]-p1[1]))  # y flipped
            bin_idx = compute_bin_idx(vec, num_bins)
            if bin_idx is not None:
                edge_map[1+bin_idx, int(p1[1]), int(p1[0])] = 1.0
                edge_map[1+bin_idx, int(p2[1]), int(p2[0])] = 1.0

        # corners
        for i in range(len(pts)):
            prev_pt = pts[i-1]
            center_pt = pts[i]
            next_pt = pts[(i+1)%len(pts)]
            cx, cy = int(center_pt[0]), int(center_pt[1])

            if 0 <= cx < W and 0 <= cy < H:
                corner_map[0, cy, cx] = 1.0  # corner existence

                # previous edge
                vec_prev = (prev_pt[0]-center_pt[0], -(prev_pt[1]-center_pt[1]))
                bin_prev = compute_bin_idx(vec_prev, num_bins)
                if bin_prev is not None:
                    corner_map[1+bin_prev, cy, cx] = 1.0

                # next edge
                vec_next = (next_pt[0]-center_pt[0], -(next_pt[1]-center_pt[1]))
                bin_next = compute_bin_idx(vec_next, num_bins)
                if bin_next is not None:
                    corner_map[1+bin_next, cy, cx] = 1.0

    # smooth each channel
    for i in range(edge_map.shape[0]):
        edge_map[i] = convolve(edge_map[i], neighbor_kernel)
        edge_map[i] = np.clip(edge_map[i], 0, 1)

    for i in range(corner_map.shape[0]):
        corner_map[i] = convolve(corner_map[i], neighbor_kernel)
        corner_map[i] = np.clip(corner_map[i], 0, 1)

    return edge_map, corner_map

# -------------------------
# Visualization helper
# -------------------------

def overlay_corner_arrows_on_corners(corner_map, num_bins=36, length=15):
    """
    Overlay arrows indicating corner directions on corner pixels only.
    Uses only corner_map; shows points as small circles.
    """
    H, W = corner_map.shape[1], corner_map.shape[2]
    overlay = np.zeros((H, W, 3), dtype=np.uint8)  # black background

    ys, xs = np.where(corner_map[0] > 0.5)  # only corner existence

    for x, y in zip(xs, ys):
        # draw the corner point
        cv2.circle(overlay, (x, y), 2, (0, 255, 0), -1)  # green dot

        # draw red arrows for each active bin
        for b in range(1, 1+num_bins):
            if corner_map[b, y, x] >= 1.0:  # only exact bins
                theta = b * 2 * np.pi / num_bins
                end_x = int(x + length * np.cos(theta))
                end_y = int(y - length * np.sin(theta))
                cv2.arrowedLine(overlay, (x, y), (end_x, end_y), (0, 0, 255), 1, tipLength=0.3)

    return overlay



def rooms_to_maskrcnn_targets(rooms, H, W, num_classes=22, margin=0):
    """
    Convert room polygons to Mask R-CNN targets: masks, boxes, labels.

    Args:
        rooms: list of room polygons (list of (x,y))
        H, W: image dimensions
        num_classes: total number of room classes
        margin: extra padding for bounding boxes

    Returns:
        dict with 'boxes', 'masks', 'labels'
    """
    masks = []
    boxes = []
    labels = []

    for idx, room in enumerate(rooms):
        # Skip invalid polygons
        if len(room) < 3:
            continue

        try:
            # Create binary mask
            mask = np.zeros((H, W), dtype=np.uint8)
            polygon = np.array(room, dtype=np.int32)

            # Clip polygon to image bounds
            polygon[:, 0] = np.clip(polygon[:, 0], 0, W - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, H - 1)

            cv2.fillPoly(mask, [polygon], 1)

            # Skip if mask is completely empty
            if mask.sum() == 0:
                continue

            # Compute bounding box
            x_min = int(np.min(polygon[:, 0]))
            y_min = int(np.min(polygon[:, 1]))
            x_max = int(np.max(polygon[:, 0]))
            y_max = int(np.max(polygon[:, 1]))

            # Apply margin
            x_min = max(x_min - margin, 0)
            y_min = max(y_min - margin, 0)
            x_max = min(x_max + margin, W - 1)
            y_max = min(y_max + margin, H - 1)

            # Validate box has positive width and height
            width = x_max - x_min
            height = y_max - y_min

            if width <= 0 or height <= 0:
                continue

            # All validation passed - add to lists
            masks.append(mask)
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(random.randint(0, num_classes - 1))

        except Exception as e:
            continue

    # Return numpy arrays (convert to tensors later in dataset)
    target = {
        "masks": np.array(masks, dtype=np.uint8) if len(masks) > 0 else np.zeros((0, H, W), dtype=np.uint8),
        "boxes": np.array(boxes, dtype=np.float32) if len(boxes) > 0 else np.zeros((0, 4), dtype=np.float32),
        "labels": np.array(labels, dtype=np.int64) if len(labels) > 0 else np.zeros((0,), dtype=np.int64)
    }

    return target
# target=rooms_to_maskrcnn_targets(rooms, 256, 256, num_classes=18, margin=0)
# print(target['boxes'])
# image=Image.open('/content/density.png')

