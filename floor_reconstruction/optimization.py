import cv2
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, MultiPolygon, box
from shapely.ops import unary_union, polygonize
from shapely.validation import make_valid
from collections import defaultdict
from graph_construction.graph_building import build_graph
from floor_reconstruction.djikstra import find_source_sink_from_graph, find_cycle_from_edge
# ============================================================================
# INITIAL ROOM PROCESSING (from document 2)
# ============================================================================

def maintain_room_consistency(room_info):
    """
    Ensure room_info has consistent polygon representation.
    Uses polygon as single source of truth.
    """
    if 'polygon' in room_info and len(room_info['polygon']) >= 3:
        polygon = room_info['polygon']

        room_info['room_edges'] = [
            (polygon[i], polygon[(i + 1) % len(polygon)])
            for i in range(len(polygon))
        ]

        room_info['all_nodes'] = polygon
        room_info['cycle'] = list(range(len(polygon)))

    return room_info


def remove_triangle_hypotenuse_from_cycle(cycle, all_nodes):
    """Remove degenerate triangle hypotenuses from cycle."""
    if len(cycle) < 4:
        return cycle, all_nodes

    new_cycle = list(cycle)
    i = 0
    while i < len(new_cycle) and len(new_cycle) > 3:
        n = len(new_cycle)

        idx0 = i % n
        idx1 = (i + 1) % n
        idx2 = (i + 2) % n

        p0 = np.array(all_nodes[new_cycle[idx0]])
        p1 = np.array(all_nodes[new_cycle[idx1]])
        p2 = np.array(all_nodes[new_cycle[idx2]])

        d01_sq = np.sum((p1 - p0)**2)
        d12_sq = np.sum((p2 - p1)**2)
        d02_sq = np.sum((p2 - p0)**2)

        tol = 50

        if d01_sq > (d12_sq + d02_sq) - tol:
            new_cycle.pop(idx1)
            continue

        if d12_sq > (d01_sq + d02_sq) - tol:
            new_cycle.pop(idx1)
            continue

        i += 1

    return new_cycle, all_nodes


def process_all_rooms(rooms_info):
    """
    Process all rooms: build graphs, find source/sink, find initial cycles.
    Immediately convert to polygon representation.
    
    Args:
        rooms_info: list of room info dicts with 'mask', 'edge_map', etc.
    
    Returns:
        room_data: list of processed room dicts with 'polygon' key
    """
    
    
    room_data = []

    for room_idx in range(len(rooms_info)):
        room_info = rooms_info[room_idx]

        # Extract room data for later use
        mask = room_info['mask']
        edgeness = room_info['edge_map'][0]
        corner_heatmap = room_info['room_corner_heatmap'][0]
        direction_hist = room_info['room_direction_histogram']

        # Build graph from room
        graph, all_nodes = build_graph(
            rooms_info,
            room_idx=room_idx,
            manhattan_tol=3,
            diagonal_penalty=100.0,
            max_connection_dist=None
        )

        # Find source and sink
        source_idx, sink_idx, starting_line = find_source_sink_from_graph(
            graph=graph, all_nodes=all_nodes, mask=mask, im_size=256, visualize=False
        )

        # Find cycle
        cycle, cost = find_cycle_from_edge(graph, source_idx, sink_idx, all_nodes)

        # Clean cycle
        cycle, all_nodes = remove_triangle_hypotenuse_from_cycle(cycle, all_nodes)

        # Convert cycle to polygon
        polygon = [all_nodes[i] for i in cycle]

        # Remove duplicate closing point
        if len(polygon) > 1 and polygon[0] == polygon[-1]:
            polygon = polygon[:-1]

        if len(polygon) < 3:
            continue

        room_data.append({
            'room_idx': room_idx,
            'polygon': polygon,
            'cost': cost,
            'mask': mask,
            'edgeness': edgeness,
            'corner_heatmap': corner_heatmap,
            'direction_hist': direction_hist,
            'viz_color': room_info.get('viz_color', (255, 200, 200)),
            'class_id': room_info.get('class_id', 0)
        })

        room_data[-1] = maintain_room_consistency(room_data[-1])

    return room_data


# ============================================================================
# SHAPELY POLYGON PROCESSING
# ============================================================================

def simplify_and_manhattanize(polygon_coords, tolerance=5.0, ortho_weight=0.1):
    """
    1. Simplifies the polygon (Douglas-Peucker).
    2. Forces almost-horizontal/vertical lines to be perfectly axis-aligned.
    """
    if len(polygon_coords) < 3:
        return None
    
    # Create Shapely polygon
    poly = Polygon(polygon_coords)
    if not poly.is_valid:
        poly = make_valid(poly)
        if isinstance(poly, MultiPolygon):
            # Take the largest chunk if validation splits it
            poly = max(poly.geoms, key=lambda a: a.area)

    # 1. Simplify to remove jitter
    poly = poly.simplify(tolerance, preserve_topology=True)
    
    # 2. Manhattanize (Orthogonalize)
    coords = list(poly.exterior.coords)
    new_coords = []
    
    if len(coords) > 0:
        new_coords.append(coords[0])
        
    for i in range(1, len(coords)):
        prev_pt = new_coords[-1]
        curr_pt = coords[i]
        
        dx = abs(curr_pt[0] - prev_pt[0])
        dy = abs(curr_pt[1] - prev_pt[1])
        
        # If line is mostly vertical, force x to match previous
        if dx < dy * ortho_weight: 
            new_pt = (prev_pt[0], curr_pt[1])
        # If line is mostly horizontal, force y to match previous
        elif dy < dx * ortho_weight:
            new_pt = (curr_pt[0], prev_pt[1])
        else:
            new_pt = curr_pt
            
        new_coords.append(new_pt)
        
    # Re-close polygon
    if new_coords[0] != new_coords[-1]:
        new_coords.append(new_coords[0])
        
    return Polygon(new_coords)


def resolve_interferences_and_snap(shapely_polys, snap_distance=10):
    """
    Handles overlaps and gaps using Shapely operations.
    1. Buffer(+) then Buffer(-) acts as a "snap" for gaps.
    2. Unary Union merges everything to find topology.
    3. Polygonize creates atomic non-overlapping tiles.
    """
    cleaned_polys = []
    
    # --- Step 1: Clean individual polygons ---
    for poly in shapely_polys:
        # Buffer(0) fixes self-intersections
        p = poly.buffer(0)
        cleaned_polys.append(p)

    # --- Step 2: Global Snapping ---
    combined_floor = unary_union([p.buffer(snap_distance/2) for p in cleaned_polys])
    combined_floor = combined_floor.buffer(-snap_distance/2)
    
    # --- Step 3: Create atomic polygons ---
    boundaries = unary_union([p.boundary for p in cleaned_polys])
    atomic_polys = list(polygonize(boundaries))
    
    # --- Step 4: Reassign atomic pieces to original rooms ---
    room_map = {i: [] for i in range(len(cleaned_polys))}
    
    for atom in atomic_polys:
        best_idx = -1
        max_overlap = 0
        atom_center = atom.centroid
        
        for i, original in enumerate(cleaned_polys):
            if original.contains(atom_center) or original.intersects(atom):
                overlap = original.intersection(atom).area
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_idx = i
        
        if best_idx != -1 and max_overlap > atom.area * 0.5:
            room_map[best_idx].append(atom)
            
    # Merge atomic pieces back into rooms
    final_result_polys = []
    for i in range(len(cleaned_polys)):
        if room_map[i]:
            merged = unary_union(room_map[i])
            merged = merged.simplify(2)
            final_result_polys.append(merged)
        else:
            final_result_polys.append(cleaned_polys[i])
            
    return final_result_polys


def process_pipeline_shapely(rooms_info, visualize=True, image=None):
    """
    Complete Shapely processing pipeline.
    
    Args:
        rooms_info: list of room info dicts
        visualize: whether to show before/after
        image: density image to display in visualization
    
    Returns:
        final_rooms_data: list of processed room dicts with refined polygons
    """
    # Step 0: Process all rooms (extract polygons from masks)
    initial_room_data = process_all_rooms(rooms_info)
    
    if not initial_room_data:
        return []
    
    # Step 1: Convert to Shapely polygons
    raw_polys = []
    for r in initial_room_data:
        pts = r['polygon']
        if len(pts) > 2:
            raw_polys.append(Polygon(pts))
    
    # Step 2: Simplify & Manhattanize individual rooms
    semi_clean = []
    for p in raw_polys:
        coords = list(p.exterior.coords)
        fixed = simplify_and_manhattanize(coords, tolerance=3.0)
        if fixed:
            semi_clean.append(fixed)
    
    # Step 3: Global Topology Repair
    final_shapely = resolve_interferences_and_snap(semi_clean, snap_distance=5)
    
    # Step 4: Convert back to dictionary format
    final_rooms_data = []
    for i, poly in enumerate(final_shapely):
        if poly.is_empty:
            continue
            
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda a: a.area)
             
        xx, yy = poly.exterior.coords.xy
        poly_points = list(zip(xx, yy))
        poly_points = poly_points[:-1]  # Remove duplicate last point
        
        # Copy original info and update polygon
        new_info = initial_room_data[i].copy()
        new_info['polygon'] = [(int(x), int(y)) for x, y in poly_points]
        final_rooms_data.append(new_info)

    # Step 5: Visualization
    if visualize:
        viz_shapely(raw_polys, final_shapely, rooms_info=rooms_info, image=image)

    return final_rooms_data


def viz_shapely(original, final, rooms_info=None, image=None):
    """Visualize before/after processing with optional ground truth and density image."""
    if rooms_info is None:
        num_cols = 2
        fig, ax = plt.subplots(1, num_cols, figsize=(12, 6))
        if num_cols == 1:
            ax = [ax]
    else:
        num_cols = 4 if image is not None else 3
        fig, ax = plt.subplots(1, num_cols, figsize=(24 if image is not None else 18, 6))
    
    # Plot Original
    for p in original:
        if p.is_empty: 
            continue
        x, y = p.exterior.xy
        ax[2].plot(x, y, linewidth=2)
    ax[2].set_title("Original Polygons from Cycle Finding")
    ax[2].set_aspect('equal')
    ax[2].invert_yaxis()  # FIX: Invert y-axis to match image coordinates
    
    # Plot Final
    for p in final:
        if p.is_empty: 
            continue
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda a: a.area)
        x, y = p.exterior.xy
        ax[3].fill(x, y, alpha=0.5)
        ax[3].plot(x, y, color='black', linewidth=1)
    ax[3].set_title("Snapped & Regularized (Shapely)")
    ax[3].set_aspect('equal')
    ax[3].invert_yaxis()  # FIX: Invert y-axis to match image coordinates
    
    # Plot Ground Truth if provided
    if rooms_info is not None:
        gt_img = np.zeros((256, 256, 3), dtype=np.float32)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(rooms_info), 10)))
        
        for idx, room_info in enumerate(rooms_info):
            if 'gt_mask' in room_info:
                gt_mask = room_info['gt_mask']
                
                if not isinstance(gt_mask, np.ndarray):
                    gt_mask = gt_mask.detach().cpu().numpy() if hasattr(gt_mask, 'detach') else np.array(gt_mask)
                
                if gt_mask.ndim > 2:
                    gt_mask = gt_mask.squeeze()
                
                for c in range(3):
                    gt_img[:, :, c] += gt_mask * colors[idx][c]
        
        ax[1].imshow(np.clip(gt_img, 0, 1))
        ax[1].set_title("Ground Truth Masks")
        ax[1].set_aspect('equal')
        
        if image is not None:
            density_img = image
            
            if not isinstance(density_img, np.ndarray):
                density_img = density_img.detach().cpu().numpy() if hasattr(density_img, 'detach') else np.array(density_img)
            
            if density_img.ndim > 2:
                density_img = density_img.squeeze()
            
            ax[0].imshow(density_img[0], cmap='viridis')
            ax[0].set_title("Density Image")
            ax[0].set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

# --- EVALUATION USAGE ---
# After getting final_rooms from Shapely pipeline:
def evaluate_final_rooms(final_rooms, rooms_info, annotations_path, im_size=256):
    """
    Evaluate final rooms using the evaluation metrics.
    
    Args:
        final_rooms: output from process_pipeline_shapely()
        rooms_info: original rooms info
        annotations_path: path to ground truth annotations.npy
        im_size: image size (default 256)
    
    Returns:
        results: evaluation metrics dict
    """
    from floor_reconstruction.eval import (
        extract_data_from_ground_truth,
        extract_data_from_rooms_info,
        evaluate_floorplan_reconstruction,
        print_evaluation_results
    )
    
    # Step 1: Extract room polygons from final_rooms
    room_polygons = []
    for room in final_rooms:
        edges = room['room_edges']
        
        if len(edges) > 0:
            poly_array = np.array(edges, dtype=np.float32)
            room_polygons.append(poly_array)
        else:
            room_polygons.append(np.array([], dtype=np.float32).reshape(0, 2))
    
    # Step 2: Load ground truth annotations
    annotations_dict = np.load(annotations_path, allow_pickle=True).item()
    gt_data = extract_data_from_ground_truth(annotations_dict)
    
    # Step 3: Extract prediction data
    pred_data = extract_data_from_rooms_info(rooms_info, final_rooms)
    
    # Step 4: Evaluate
    results = evaluate_floorplan_reconstruction(pred_data, gt_data, im_size=im_size)
    
    # Step 5: Print results
    print_evaluation_results(results)
    
    return results


