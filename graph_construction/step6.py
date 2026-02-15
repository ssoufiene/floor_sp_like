import numpy as np
import torch 
import matplotlib.pyplot as plt 

import numpy as np
import torch 
import matplotlib.pyplot as plt 

def step6_build_rooms_info(masks, eroded_masks, dilated_masks, room_corners, room_edge_maps,
                           room_histograms, corner_pred, gt_mask, visualize=True):
    

    if isinstance(corner_pred, torch.Tensor):
        corner_pred = corner_pred.cpu().detach().numpy()
    if isinstance(dilated_masks, torch.Tensor):
        dilated_masks = dilated_masks.detach().numpy()
    if isinstance(eroded_masks, torch.Tensor):
        eroded_masks = eroded_masks.detach().numpy()
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().detach().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.cpu().detach().numpy()

    corner_heatmap = corner_pred[0]  
    rooms_info = []
    
    num_rooms = len(dilated_masks)
    num_gt_masks = len(gt_mask) if gt_mask is not None else 0
    
    
  

    for room_idx in range(num_rooms):
        room_corner_heatmap = np.zeros_like(corner_heatmap)
        for c in room_corners[room_idx]:
            x, y = c['corner']
            y1, y2 = max(0, y-5), min(corner_heatmap.shape[1], y+5)
            x1, x2 = max(0, x-5), min(corner_heatmap.shape[2], x+5)
            room_corner_heatmap[:, y1:y2, x1:x2] = corner_heatmap[:, y1:y2, x1:x2]

        corner_tuples = [tuple(c['corner']) for c in room_corners[room_idx]]

        if gt_mask is not None and room_idx < num_gt_masks:
            room_gt_mask = gt_mask[room_idx]
        else:
            room_gt_mask = np.zeros_like(dilated_masks[room_idx])

        room_info = {
            'corners_info': corner_tuples,
            'mask': dilated_masks[room_idx],
            'eroded_mask': eroded_masks[room_idx],
            'edge_map': room_edge_maps[room_idx],
            'room_corner_heatmap': room_corner_heatmap,
            'room_direction_histogram': room_histograms[room_idx],
            'gt_mask': room_gt_mask,
        }

        rooms_info.append(room_info)

        
        hist = room_info['room_direction_histogram']
      

    return rooms_info