from utils import extract_faces , remove_outer_face
import numpy as np 
import cv2
def evaluate_corner_precision_recall(pred_corners, gt_corners, distance_threshold=10):
    """
    Evaluate corner precision/recall.
    A corner is successfully reconstructed if there is a ground-truth room corner
    within distance_threshold pixels.
    """
    if len(pred_corners) == 0 and len(gt_corners) == 0:
        return 1.0, 1.0, 1.0, 0
    if len(pred_corners) == 0:
        return 0.0, 0.0, 0.0, 0
    if len(gt_corners) == 0:
        return 0.0, 0.0, 0.0, 0

    pred_corners = np.array(pred_corners)
    gt_corners = np.array(gt_corners)

    diff = pred_corners[:, None, :] - gt_corners[None, :, :]
    distances = np.sqrt((diff ** 2).sum(axis=2))

    matched_gt = set()
    matched_pred = set()

    flat_indices = np.argsort(distances.flatten())

    for flat_idx in flat_indices:
        pred_idx = flat_idx // len(gt_corners)
        gt_idx = flat_idx % len(gt_corners)

        if distances[pred_idx, gt_idx] > distance_threshold:
            break

        if pred_idx not in matched_pred and gt_idx not in matched_gt:
            matched_pred.add(pred_idx)
            matched_gt.add(gt_idx)

    tp = len(matched_pred)
    fp = len(pred_corners) - tp
    fn = len(gt_corners) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1, tp


def evaluate_edge_precision_recall(pred_edges, gt_edges, pred_corners, gt_corners,
                                   corner_distance_threshold=10):
    """
    Evaluate edge precision/recall.
    An edge is successfully reconstructed if its two end-points pass the corner test
    and the corresponding edge belongs to the ground-truth.
    """
    if len(pred_edges) == 0 and len(gt_edges) == 0:
        return 1.0, 1.0, 1.0, 0
    if len(pred_edges) == 0:
        return 0.0, 0.0, 0.0, 0
    if len(gt_edges) == 0:
        return 0.0, 0.0, 0.0, 0

    pred_corners = np.array(pred_corners)
    gt_corners = np.array(gt_corners)

    diff = pred_corners[:, None, :] - gt_corners[None, :, :]
    distances = np.sqrt((diff ** 2).sum(axis=2))

    corner_mapping = {}
    matched_gt = set()
    matched_pred = set()

    flat_indices = np.argsort(distances.flatten())
    for flat_idx in flat_indices:
        pred_idx = flat_idx // len(gt_corners)
        gt_idx = flat_idx % len(gt_corners)

        if distances[pred_idx, gt_idx] > corner_distance_threshold:
            break

        if pred_idx not in matched_pred and gt_idx not in matched_gt:
            corner_mapping[pred_idx] = gt_idx
            matched_pred.add(pred_idx)
            matched_gt.add(gt_idx)

    gt_edge_set = set()
    for edge in gt_edges:
        c1, c2 = edge
        gt_edge_set.add((min(c1, c2), max(c1, c2)))

    matched_edges = 0
    for pred_edge in pred_edges:
        pred_c1, pred_c2 = pred_edge

        if pred_c1 in corner_mapping and pred_c2 in corner_mapping:
            gt_c1 = corner_mapping[pred_c1]
            gt_c2 = corner_mapping[pred_c2]
            normalized_edge = (min(gt_c1, gt_c2), max(gt_c1, gt_c2))

            if normalized_edge in gt_edge_set:
                matched_edges += 1

    tp = matched_edges
    fp = len(pred_edges) - tp
    fn = len(gt_edges) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1, tp




def evaluate_room_precision_recall(pred_rooms, gt_rooms, iou_threshold=0.7, im_size=256):
    """
    Evaluate room precision/recall.
    A room is successfully reconstructed if there exists a room in the
    ground-truth with IOU > threshold.
    Uses greedy matching to find the best assignment.
    """
    if len(pred_rooms) == 0 and len(gt_rooms) == 0:
        return 1.0, 1.0, 1.0, 0
    if len(pred_rooms) == 0:
        return 0.0, 0.0, 0.0, 0
    if len(gt_rooms) == 0:
        return 0.0, 0.0, 0.0, 0

    # Compute IOU matrix between all pred and gt rooms
    num_pred = len(pred_rooms)
    num_gt = len(gt_rooms)
    iou_matrix = np.zeros((num_pred, num_gt))

    for i, pred_room in enumerate(pred_rooms):
        for j, gt_room in enumerate(gt_rooms):
            iou_matrix[i, j] = polygon_iou(pred_room, gt_room, im_size)

    # Greedy matching: match highest IOU pairs first
    matched_pred = set()
    matched_gt = set()

    # Flatten and sort by IOU descending
    flat_indices = np.argsort(-iou_matrix.flatten())

    for flat_idx in flat_indices:
        pred_idx = flat_idx // num_gt
        gt_idx = flat_idx % num_gt

        iou = iou_matrix[pred_idx, gt_idx]
        if iou <= iou_threshold:
            break

        if pred_idx not in matched_pred and gt_idx not in matched_gt:
            matched_pred.add(pred_idx)
            matched_gt.add(gt_idx)

    tp = len(matched_pred)
    fp = num_pred - tp
    fn = num_gt - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1, tp


def evaluate_floorplan_reconstruction(pred_data, gt_data, im_size=256,
                                      corner_threshold=10, iou_threshold=0.7):
    """
    Comprehensive evaluation of floorplan reconstruction.

    Args:
        pred_data: Dict with keys:
            - 'rooms': List of room polygons [[(x,y), ...], ...]
            - 'corners': List of all corner coordinates [(x,y), ...]
            - 'edges': List of edges [(corner_idx1, corner_idx2), ...]
        gt_data: Dict with keys (same structure as pred_data)
        im_size: Image size
        corner_threshold: Distance threshold for corner matching (pixels)
        iou_threshold: IOU threshold for room matching

    Returns:
        results: Dict with all evaluation metrics
    """
    results = {}

    # 1. Corner Precision/Recall
    corner_prec, corner_rec, corner_f1, corner_tp = evaluate_corner_precision_recall(
        pred_data['corners'], gt_data['corners'], corner_threshold
    )
    results['corner'] = {
        'precision': corner_prec,
        'recall': corner_rec,
        'f1': corner_f1,
        'tp': corner_tp,
        'fp': len(pred_data['corners']) - corner_tp,
        'fn': len(gt_data['corners']) - corner_tp
    }

    # 2. Edge Precision/Recall
    edge_prec, edge_rec, edge_f1, edge_tp = evaluate_edge_precision_recall(
        pred_data['edges'], gt_data['edges'],
        pred_data['corners'], gt_data['corners'],
        corner_threshold
    )
    results['edge'] = {
        'precision': edge_prec,
        'recall': edge_rec,
        'f1': edge_f1,
        'tp': edge_tp,
        'fp': len(pred_data['edges']) - edge_tp,
        'fn': len(gt_data['edges']) - edge_tp
    }

    # 3. Room Precision/Recall
    pred_rooms = pred_data['rooms']
    gt_rooms = gt_data['rooms']

    room_prec, room_rec, room_f1, room_tp = evaluate_room_precision_recall(
        pred_rooms, gt_rooms, iou_threshold, im_size
    )
    results['room'] = {
        'precision': room_prec,
        'recall': room_rec,
        'f1': room_f1,
        'tp': room_tp,
        'fp': len(pred_rooms) - room_tp,
        'fn': len(gt_rooms) - room_tp
    }

    return results


def print_evaluation_results(results):
    """
    Pretty print evaluation results.
    """
    print("=" * 80)
    print("FLOORPLAN RECONSTRUCTION EVALUATION RESULTS")
    print("=" * 80)

    for metric_name in ['corner', 'edge', 'room']:
        if metric_name in results:
            metrics = results[metric_name]
            print(f"\n{metric_name.upper()} METRICS:")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1:        {metrics['f1']:.4f}")
            print(f"  TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")

    print("=" * 80)





def extract_data_from_ground_truth(annotations):
    """
    Extract ground truth data from annotations.
    """
    all_faces = extract_faces(annotations)
    rooms = remove_outer_face(all_faces)

    room_polygons = [[(x, y) for x, y in room] for room in rooms]

    all_corners = set()
    for poly in room_polygons:
        for corner in poly:
            all_corners.add(tuple(corner))
    all_corners = list(all_corners)

    corner_to_idx = {corner: idx for idx, corner in enumerate(all_corners)}

    all_edges = set()
    for poly in room_polygons:
        for i in range(len(poly)):
            c1 = tuple(poly[i])
            c2 = tuple(poly[(i + 1) % len(poly)])
            idx1 = corner_to_idx[c1]
            idx2 = corner_to_idx[c2]
            edge = (min(idx1, idx2), max(idx1, idx2))
            all_edges.add(edge)
    all_edges = list(all_edges)

    return {
        'rooms': room_polygons,
        'corners': all_corners,
        'edges': all_edges
    }


def extract_data_from_rooms_info(rooms_info, final_rooms):
    """Extract data from pipeline results."""
    room_polygons = []
    for room in final_rooms:
        edges = room['room_edges']
        if len(edges) > 0:
            poly_array = np.array(edges, dtype=np.float32)
            # Flatten properly and convert to Python floats
            polygon = []
            for p in poly_array:
                p_flat = np.array(p).flatten()
                x = round(float(p_flat[0]), 2)
                y = round(float(p_flat[1]), 2)
                polygon.append((x, y))
            room_polygons.append(polygon)

    all_corners = set()
    for poly in room_polygons:
        for corner in poly:
            all_corners.add((corner[0], corner[1]))
    all_corners = list(all_corners)

    corner_to_idx = {corner: idx for idx, corner in enumerate(all_corners)}

    all_edges = set()
    for poly in room_polygons:
        for i in range(len(poly)):
            c1 = poly[i]
            c2 = poly[(i + 1) % len(poly)]
            if c1 in corner_to_idx and c2 in corner_to_idx:
                idx1 = corner_to_idx[c1]
                idx2 = corner_to_idx[c2]
                edge = (min(idx1, idx2), max(idx1, idx2))
                all_edges.add(edge)
    all_edges = list(all_edges)

    return {
        'rooms': room_polygons,
        'corners': all_corners,
        'edges': all_edges
    }


def polygon_iou(poly1, poly2, im_size=256):
    """
    Compute intersection-over-union between two polygons.
    """
    if len(poly1) < 3 or len(poly2) < 3:
        return 0.0

    mask1 = np.zeros((im_size, im_size), dtype=np.uint8)
    mask2 = np.zeros((im_size, im_size), dtype=np.uint8)

    # Ensure integer coordinates and proper shape
    poly1_np = np.array(poly1, dtype=np.int32)
    poly2_np = np.array(poly2, dtype=np.int32)
    
    # Clip to image bounds
    poly1_np = np.clip(poly1_np, 0, im_size - 1)
    poly2_np = np.clip(poly2_np, 0, im_size - 1)
    
    poly1_np = poly1_np.reshape((-1, 1, 2))
    poly2_np = poly2_np.reshape((-1, 1, 2))

    cv2.fillPoly(mask1, [poly1_np], 1)
    cv2.fillPoly(mask2, [poly2_np], 1)

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0

    return intersection / union
