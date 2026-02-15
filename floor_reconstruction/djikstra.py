import heapq
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes


def get_room_bbox(room_corners, im_size=256, padding=5):
    """Get bounding box around room corners with padding."""
    xs = [c[0] for c in room_corners]
    ys = [c[1] for c in room_corners]

    x_min = max(0, min(xs) - padding)
    y_min = max(0, min(ys) - padding)
    x_max = min(im_size, max(xs) + padding)
    y_max = min(im_size, max(ys) + padding)

    return (x_min, y_min, x_max - x_min, y_max - y_min)


def compute_starting_line(source_c, end_c, bbox, mask):
    """Compute starting line perpendicular to source-sink edge."""
    center_x = (source_c[0] + end_c[0]) / 2
    center_y = (source_c[1] + end_c[1]) / 2

    length = np.sqrt((end_c[1] - source_c[1]) ** 2 + (end_c[0] - source_c[0]) ** 2)

    if length == 0:
        return None, False

    norm_vec = (-(end_c[1] - source_c[1]) / length,
                 (end_c[0] - source_c[0]) / length)

    i = 1
    cross_mask = False
    while True:
        end_1_x = int(np.round(center_x + norm_vec[0] * i))
        end_1_y = int(np.round(center_y + norm_vec[1] * i))

        if (end_1_x >= bbox[0] + bbox[2] or end_1_x <= bbox[0] or
            end_1_y >= bbox[1] + bbox[3] or end_1_y <= bbox[1]):
            break

        if 0 <= end_1_y < mask.shape[0] and 0 <= end_1_x < mask.shape[1]:
            if mask[end_1_y, end_1_x] == 1:
                cross_mask = True
                break
        i += 1
    end_1 = (end_1_x, end_1_y)

    i = -1
    while True:
        end_2_x = int(np.round(center_x + norm_vec[0] * i))
        end_2_y = int(np.round(center_y + norm_vec[1] * i))

        if (end_2_x >= bbox[0] + bbox[2] or end_2_x <= bbox[0] or
            end_2_y >= bbox[1] + bbox[3] or end_2_y <= bbox[1]):
            break

        if 0 <= end_2_y < mask.shape[0] and 0 <= end_2_x < mask.shape[1]:
            if mask[end_2_y, end_2_x] == 1:
                cross_mask = True
                break
        i -= 1
    end_2 = (end_2_x, end_2_y)

    return (end_1, end_2), cross_mask


def find_source_sink_from_graph(graph, all_nodes, mask, im_size=256, visualize=True):
    """
    Find source and sink from graph nodes using TRUE DIAGONAL.

    LOGIC:
    1. Compute distances between ALL pairs of nodes in graph
    2. Find the pair with MAXIMUM distance = TRUE DIAGONAL
    3. Validate that starting line crosses room mask
    4. Source = one end of diagonal, Sink = other end
    """
   

    n_nodes = len(all_nodes)

    bbox = get_room_bbox(all_nodes, im_size)


    connected_nodes = set()
    for u in graph:
        if len(graph[u]) > 0:
            connected_nodes.add(u)
            connected_nodes.update(graph[u].keys())

    connected_nodes = list(connected_nodes)


    all_pairs = []
    for i in range(len(connected_nodes)):
        for j in range(i + 1, len(connected_nodes)):
            node_i = connected_nodes[i]
            node_j = connected_nodes[j]
            c1 = all_nodes[node_i]
            c2 = all_nodes[node_j]
            dist = np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)
            all_pairs.append({
                'i': node_i,
                'j': node_j,
                'dist': dist,
                'c1': c1,
                'c2': c2
            })

    all_pairs.sort(key=lambda x: x['dist'], reverse=True)

    



    source_idx = None
    sink_idx = None
    starting_line = None

    for pair in all_pairs:
        i, j = pair['i'], pair['j']
        c1, c2 = pair['c1'], pair['c2']

        sl, cross_mask = compute_starting_line(c1, c2, bbox, mask)

        if sl is not None and cross_mask:
            source_idx = i
            sink_idx = j
            starting_line = sl
            break

    if source_idx is not None and sink_idx is not None:
        source_corner = all_nodes[source_idx]
        sink_corner = all_nodes[sink_idx]
        diagonal_dist = np.sqrt((source_corner[0] - sink_corner[0])**2 +
                                (source_corner[1] - sink_corner[1])**2)
        
    else:
        if all_pairs:
            pair = all_pairs[0]
            source_idx = pair['i']
            sink_idx = pair['j']
            c1, c2 = pair['c1'], pair['c2']
            starting_line = (c1, c2)

    if visualize and source_idx is not None:
        visualize_source_sink(graph, all_nodes, source_idx, sink_idx,
                              starting_line, mask, im_size)

    return source_idx, sink_idx, starting_line


def visualize_source_sink(graph, all_nodes, source_idx, sink_idx, starting_line, mask, im_size=256):
    """Visualize the selected source-sink edge."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(mask, cmap='Blues', alpha=0.5)

    for u in graph:
        for v in graph[u]:
            if u < v:
                p1, p2 = all_nodes[u], all_nodes[v]
                axes[0].plot([p1[0], p2[0]], [p1[1], p2[1]],
                           'gray', alpha=0.2, linewidth=0.5)

    for i, (x, y) in enumerate(all_nodes):
        axes[0].scatter(x, y, c='blue', s=30, zorder=5, edgecolors='black', linewidths=0.5)

    axes[0].set_title(f"Graph: {len(all_nodes)} nodes")
    axes[0].set_xlim(0, im_size)
    axes[0].set_ylim(im_size, 0)
    axes[0].axis('off')

    axes[1].imshow(mask, cmap='Blues', alpha=0.5)

    for i, (x, y) in enumerate(all_nodes):
        if i == source_idx:
            color, marker, size = 'green', 's', 250
            label = f'Source ({i})'
        elif i == sink_idx:
            color, marker, size = 'red', '^', 250
            label = f'Sink ({i})'
        else:
            color, marker, size = 'orange', 'o', 30
            label = None

        axes[1].scatter(x, y, c=color, s=size, marker=marker,
                       zorder=5, edgecolors='black', linewidths=1.5,
                       label=label if label else None)

    source_corner = all_nodes[source_idx]
    sink_corner = all_nodes[sink_idx]
    diagonal_dist = np.sqrt((source_corner[0] - sink_corner[0])**2 +
                            (source_corner[1] - sink_corner[1])**2)

    axes[1].plot([source_corner[0], sink_corner[0]],
                [source_corner[1], sink_corner[1]],
                'g-', linewidth=4, label=f'Diagonal ({diagonal_dist:.0f} px)')

    if starting_line:
        axes[1].plot([starting_line[0][0], starting_line[1][0]],
                    [starting_line[0][1], starting_line[1][1]],
                    'r--', linewidth=3, label='Starting Line')

        mid_x = (source_corner[0] + sink_corner[0]) / 2
        mid_y = (source_corner[1] + sink_corner[1]) / 2
        axes[1].scatter(mid_x, mid_y, c='yellow', s=150, marker='*',
                       zorder=6, edgecolors='black', linewidths=2)

    axes[1].legend(loc='upper right')
    axes[1].set_title(f"TRUE DIAGONAL: Node {source_idx} ↔ Node {sink_idx}")
    axes[1].set_xlim(0, im_size)
    axes[1].set_ylim(im_size, 0)
    axes[1].axis('off')

    plt.suptitle(f"Source/Sink Selection from Graph", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def get_side(p, s, e):
    """Determines which side of line segment s-e point p is on."""
    return (p[0] - s[0]) * (e[1] - s[1]) - (p[1] - s[1]) * (e[0] - s[0])


def dijkstra_on_side(graph, source_idx, sink_idx, all_nodes, side=1):
    """
    Dijkstra that only considers nodes on a specific side of the source-sink line.
    side=1 for 'above/left', side=-1 for 'below/right'.
    """
    n = len(graph)
    dists = [np.inf] * n
    prevs = [None] * n
    pq = [(0, source_idx)]

    source_pt = all_nodes[source_idx]
    sink_pt = all_nodes[sink_idx]
    dists[source_idx] = 0

    while pq:
        d, u = heapq.heappop(pq)
        if d > dists[u]:
            continue
        if u == sink_idx:
            break

        for v, weight in graph[u].items():
            if (u == source_idx and v == sink_idx) or (u == sink_idx and v == source_idx):
                continue

            if v != source_idx and v != sink_idx:
                v_side = get_side(all_nodes[v], source_pt, sink_pt)
                if side * v_side < -1e-5:
                    continue

            new_dist = d + weight
            if new_dist < dists[v]:
                dists[v] = new_dist
                prevs[v] = u
                heapq.heappush(pq, (new_dist, v))

    if dists[sink_idx] == np.inf:
        return []

    path = []
    curr = sink_idx
    while curr is not None:
        path.append(curr)
        curr = prevs[curr]
    return path[::-1]


def find_cycle_from_edge(graph, source_idx, sink_idx, all_nodes):
    """
    Finds a closed cycle by finding two distinct paths from Source to Sink.
    Path 1 goes 'above/left' of the line, Path 2 goes 'below/right'.

    If only one side has a path, uses that path + direct diagonal back.
    """
    path_1 = dijkstra_on_side(graph, source_idx, sink_idx, all_nodes, side=1)
    path_2 = dijkstra_on_side(graph, source_idx, sink_idx, all_nodes, side=-1)

    path_1_valid = len(path_1) >= 2 and path_1[0] == source_idx and path_1[-1] == sink_idx
    path_2_valid = len(path_2) >= 2 and path_2[0] == source_idx and path_2[-1] == sink_idx

    if path_1_valid and path_2_valid:
        cycle = path_1[:-1] + path_2[::-1][:-1]
        cycle_cost = _compute_cycle_cost(cycle, graph)
        return cycle, cycle_cost

    if path_1_valid and not path_2_valid:
        cycle = path_1
        cycle_cost = _compute_cycle_cost(cycle, graph)
        return cycle, cycle_cost

    if path_2_valid and not path_1_valid:
        cycle = path_2
        cycle_cost = _compute_cycle_cost(cycle, graph)
        return cycle, cycle_cost

    return [], np.inf


def _compute_cycle_cost(cycle, graph):
    """Compute total cost for the cycle."""
    if len(cycle) < 2:
        return np.inf

    cycle_cost = 0
    for i in range(len(cycle)):
        u = cycle[i]
        v = cycle[(i + 1) % len(cycle)]
        cycle_cost += graph.get(u, {}).get(v, 1000)
    return cycle_cost


def cycle_to_mask(cycle, all_nodes, im_size=256):
    """Convert cycle to filled room mask."""
    if len(cycle) < 3:
        return np.zeros((im_size, im_size), dtype=np.float32), 0

    coords = [all_nodes[i] for i in cycle]

    edge_mask = np.zeros((im_size, im_size), dtype=np.float32)
    for i in range(len(coords)):
        p1 = coords[i]
        p2 = coords[(i + 1) % len(coords)]
        cv2.line(edge_mask, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 1, 1)

    room_mask = binary_fill_holes(edge_mask).astype(np.float32)
    return room_mask, room_mask.sum()


def compute_iou(mask1, mask2):
    """Compute IoU between two masks."""
    intersection = (mask1 * mask2).sum()
    union = ((mask1 + mask2) > 0).sum()
    return intersection / union if union > 0 else 0


def visualize_room_cycle(all_nodes, cycle, source_idx, sink_idx, mask=None, title="Reconstructed Room"):
    """
    Visualizes the generated cycle as a polygon over the floorplan.
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    if mask is not None:
        ax.imshow(mask, cmap='gray', alpha=0.3)

    if len(cycle) < 2:
        return

    coords = np.array([all_nodes[i] for i in cycle + [cycle[0]]])

    ax.plot(coords[:, 0], coords[:, 1], 'g-', linewidth=2.5, label='Room Boundary', zorder=3)

    ax.scatter(coords[:, 0], coords[:, 1], c='blue', s=20, zorder=4)

    src_pt = all_nodes[source_idx]
    snk_pt = all_nodes[sink_idx]
    ax.scatter([src_pt[0]], [src_pt[1]], c='lime', s=100, label='Source', edgecolors='black', zorder=5)
    ax.scatter([snk_pt[0]], [snk_pt[1]], c='red', s=100, label='Sink', edgecolors='black', zorder=5)

    ax.plot([src_pt[0], snk_pt[0]], [src_pt[1], snk_pt[1]], 'r--', alpha=0.6, label='Starting Line')

    ax.set_title(title)
    ax.set_aspect('equal')
    ax.legend()
    plt.tight_layout()
    plt.show()