import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from numba import njit
from tqdm import tqdm


@njit
def _align_nodes_hv_fast(all_nodes_arr, width, height, tol=2):
    """
    Aligns nodes horizontally and vertically with bounds checking.
    """
    n_nodes = len(all_nodes_arr)

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue

            for k in range(n_nodes):
                if k == i or k == j:
                    continue

                Ax, Ay = all_nodes_arr[i, 0], all_nodes_arr[i, 1]
                Bx, By = all_nodes_arr[j, 0], all_nodes_arr[j, 1]
                Cx, Cy = all_nodes_arr[k, 0], all_nodes_arr[k, 1]

                if abs(Ay - Cy) <= tol:
                    if abs(By - Ay) <= tol:
                        new_y = round(Ay)
                        if new_y >= height:
                            new_y = height - 1
                        if new_y < 0:
                            new_y = 0
                        all_nodes_arr[j, 1] = new_y

                elif abs(Ax - Cx) <= tol:
                    if abs(Bx - Ax) <= tol:
                        new_x = round(Ax)
                        if new_x >= width:
                            new_x = width - 1
                        if new_x < 0:
                            new_x = 0
                        all_nodes_arr[j, 0] = new_x

    return all_nodes_arr


def align_nodes_safe(all_nodes, im_size=256):
    """Safe wrapper to handle data types and Numba calling."""
    if not all_nodes:
        return []

    nodes_arr = np.array(all_nodes, dtype=np.float64)
    aligned_arr = _align_nodes_hv_fast(nodes_arr, im_size, im_size, tol=2)

    return [tuple(pt) for pt in aligned_arr]


@njit
def get_edge_pixels_fast(x1, y1, x2, y2):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    d0 = abs(x2 - x1)
    d1 = abs(y2 - y1)
    n = int(max(d0, d1) + 1)
    result = np.empty((n, 2), dtype=np.int32)

    if d0 > d1:
        for i in range(n):
            t = i / max(d0, 1)
            result[i, 0] = np.int32(x1 + t * (x2 - x1))
            result[i, 1] = np.int32(round(y1 + t * (y2 - y1)))
    else:
        for i in range(n):
            t = i / max(d1, 1)
            result[i, 0] = np.int32(round(x1 + t * (x2 - x1)))
            result[i, 1] = np.int32(y1 + t * (y2 - y1))
    return result


def _compute_path_cost_fast(x1, y1, x2, y2, eroded, edgeness, debug=False):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    if debug:
        print("\n" + "-" * 60)
        print(f"[DEBUG] Path cost from ({x1},{y1}) -> ({x2},{y2})")
        print(f"[DEBUG] eroded shape: {eroded.shape}")
        print(f"[DEBUG] edgeness shape: {edgeness.shape}")

    path_pixels = get_edge_pixels_fast(x1, y1, x2, y2)

    if debug:
        print(f"[DEBUG] Path length: {len(path_pixels)} pixels")

    total_cost = 0.0
    max_y, max_x = eroded.shape

    for i in range(len(path_pixels)):
        px, py = int(path_pixels[i, 0]), int(path_pixels[i, 1])

        # Bounds check
        if not (0 <= px < max_x and 0 <= py < max_y):
            if debug:
                print(
                    f"[DEBUG] ❌ Out-of-bounds pixel at index {i}: "
                    f"(px={px}, py={py}) — returning inf"
                )
            return np.inf

        pixel_cost = 0.0

        # Obstacle penalty
        if eroded[py, px] == 1:
            pixel_cost += 100.0
            if debug:
                print(
                    f"[DEBUG] ⚠️ Obstacle at ({px},{py}) "
                    f"+100.0 penalty"
                )

        # Edge confidence penalty
        edge_cost = (1.0 - edgeness[py, px]) * 0.3
        pixel_cost += edge_cost

        if debug:
            print(
                f"[DEBUG] Pixel {i:03d} | "
                f"({px},{py}) | "
                f"edgeness={edgeness[py, px]:.3f} | "
                f"edge_cost={edge_cost:.3f} | "
                f"pixel_cost={pixel_cost:.3f}"
            )

        total_cost += pixel_cost

    if debug:
        print(f"[DEBUG] ✅ Total path cost: {total_cost:.3f}")
        print("-" * 60)

    return total_cost


def check_path_in_mask(x1, y1, x2, y2, mask, debug=False):
    """
    Check if entire path between two points is within mask boundary.
    Returns True if path is valid (all pixels in mask), False otherwise.
    """
    path_pixels = get_edge_pixels_fast(x1, y1, x2, y2)
    max_y, max_x = mask.shape
    
    for i in range(len(path_pixels)):
        px, py = int(path_pixels[i, 0]), int(path_pixels[i, 1])
        
        # Check bounds
        if not (0 <= px < max_x and 0 <= py < max_y):
            if debug:
                print(f"  [MASK] Out of bounds: ({px},{py})")
            return False
        
        # Check if pixel is in mask (mask value should be 1 for valid region)
        if mask[py, px] != 1:
            if debug:
                print(f"  [MASK] Pixel outside mask: ({px},{py})")
            return False
    
    return True


@njit
def compute_direction_penalty(x1, y1, x2, y2, tol=3):
    """
    Compute penalty based on edge direction.
    Horizontal/Vertical: LOW cost (1.0), Diagonal: HIGH cost (100.0)
    """
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)

    if dy <= tol and dx > tol:
        return 1.0

    if dx <= tol and dy > tol:
        return 1.0

    if dx == 0 and dy == 0:
        return 1.0

    angle_rad = np.arctan2(dy, dx)
    angle_deg = np.abs(np.degrees(angle_rad))

    dist_from_horizontal = min(angle_deg, abs(180 - angle_deg))
    dist_from_vertical = abs(90 - angle_deg)
    dist_from_axis = min(dist_from_horizontal, dist_from_vertical)

    penalty = 1.0 + (dist_from_axis / 45.0) * 99.0

    return penalty


def build_graph(rooms_info, room_idx=0, manhattan_tol=3, diagonal_penalty=100.0,
                max_connection_dist=None):
    """
    Build pixel graph with direction-based costs.
    Horizontal/Vertical edges have LOW cost, diagonal edges have HIGH cost.
    Removes connections that fall outside the mask.
    """
    room_info = rooms_info[room_idx]

    all_nodes = room_info['corners_info']
    mask = room_info['mask']
    eroded = room_info['eroded_mask']
    edgeness = room_info['edge_map'][0]
    corner_heatmap = room_info['room_corner_heatmap'][0]
    histogram = room_info['room_direction_histogram']
    top_bins = sorted(histogram.items(), key=lambda x: x[1], reverse=True)[:2]
    directions_rad = [np.radians(bin_idx * 10) for bin_idx, count in top_bins]

    
    total_start = time.time()
    all_nodes = align_nodes_safe(all_nodes, im_size=256)
    all_nodes = [(int(round(x)), int(round(y))) for x, y in all_nodes]

    n_nodes = len(all_nodes)
    

    nodes_arr = np.array(all_nodes, dtype=np.float64)
    kdtree = cKDTree(nodes_arr)

    if max_connection_dist is not None:
        pairs = kdtree.query_pairs(r=max_connection_dist, output_type='ndarray')
    else:
        pairs = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                pairs.append([i, j])
        pairs = np.array(pairs)

    graph = {i: {} for i in range(n_nodes)}
    complexity_term = 1.0

    valid_edges = 0
    hv_edges = 0
    diagonal_edges = 0
    skipped_cost = 0
    skipped_mask = 0

    with tqdm(total=len(pairs), desc="🔗 Edges", unit="pair",
              bar_format='{l_bar}{bar:30}{r_bar}') as pbar:

        for idx in range(len(pairs)):
            i, j = pairs[idx]
            x1, y1 = all_nodes[i]
            x2, y2 = all_nodes[j]

            debug_info = f"Edge {i}-{j}: ({x1},{y1}) -> ({x2},{y2})"

            skip_edge = False
            for k in range(n_nodes):
                if k == i or k == j:
                    continue
                xk, yk = all_nodes[k]
                if abs(y1 - yk) <= manhattan_tol and abs(y2 - yk) <= manhattan_tol:
                    if (x1 < xk < x2) or (x2 < xk < x1):
                        skip_edge = True
                        break
                if abs(x1 - xk) <= manhattan_tol and abs(x2 - xk) <= manhattan_tol:
                    if (y1 < yk < y2) or (y2 < yk < y1):
                        skip_edge = True
                        break

            if skip_edge:
                pbar.update(1)
                continue

            # CHECK: Verify entire path is within mask
            if not check_path_in_mask(x1, y1, x2, y2, mask, debug=False):
                skipped_mask += 1
                pbar.update(1)
                continue

            try:
                path_cost = _compute_path_cost_fast(x1, y1, x2, y2, mask, edgeness)
                if np.isinf(path_cost):
                    skipped_cost += 1
                    path_pixels = get_edge_pixels_fast(x1, y1, x2, y2)
                    for px, py in path_pixels:
                        if px < 0 or py < 0 or px >= mask.shape[1] or py >= mask.shape[0]:
                            print(f"     Out of bounds pixel: ({px},{py})")
                    pbar.update(1)
                    continue
            except Exception as e:
                skipped_cost += 1
                pbar.update(1)
                continue

            dir_penalty = compute_direction_penalty(x1, y1, x2, y2, tol=manhattan_tol)

            if dir_penalty <= 1.5:
                hv_edges += 1
            else:
                diagonal_edges += 1

            edge_cost = (path_cost + complexity_term) * dir_penalty

            if mask[y2, x2] != 1:
                corner_cost = 0.4 * (1 - corner_heatmap[y2, x2])
                edge_cost += corner_cost

            graph[i][j] = edge_cost
            graph[j][i] = edge_cost
            valid_edges += 1

            

            pbar.update(1)

    total_time = time.time() - total_start
    
    return graph, all_nodes


def plot_graph_with_costs(graph, all_nodes, mask=None, figsize=(12, 12), max_edges=2000):
    """
    Visualize the graph with edge colors based on cost.
    Low cost = green, High cost = red
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    if mask is not None:
        ax.imshow(np.zeros_like(mask), cmap='gray', alpha=0.3)

    edges = []
    costs = []
    edges_drawn = set()

    for i in graph:
        for j in graph[i]:
            if (j, i) in edges_drawn:
                continue
            edges_drawn.add((i, j))
            edges.append((i, j))
            costs.append(graph[i][j])

    if len(costs) == 0:
        print("No edges to plot!")
        return fig, ax

    costs = np.array(costs)
    cost_min, cost_max = costs.min(), costs.max()
    if cost_max > cost_min:
        costs_norm = (costs - cost_min) / (cost_max - cost_min)
    else:
        costs_norm = np.zeros_like(costs)

    cmap = plt.cm.RdYlGn_r

    for idx, (i, j) in enumerate(edges[:max_edges]):
        x1, y1 = all_nodes[i]
        x2, y2 = all_nodes[j]
        color = cmap(costs_norm[idx])
        ax.plot([x1, x2], [y1, y2], color=color, alpha=0.8, linewidth=1.0)

    nodes_x = [n[0] for n in all_nodes]
    nodes_y = [n[1] for n in all_nodes]
    ax.scatter(nodes_x, nodes_y, c='blue', s=30, zorder=5, edgecolors='white', linewidths=0.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(cost_min, cost_max))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
    cbar.set_label('Edge Cost')

    ax.set_title(f"Graph with Cost Coloring ({len(edges)} edges)")
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.show()

    return fig, ax