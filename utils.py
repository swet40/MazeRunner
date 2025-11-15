# utils.py
import numpy as np
import torch

def make_input_tensor(grid, start, goal):
    """
    Create 3-channel input for the CNN:
    - Channel 0: obstacle map
    - Channel 1: start position (one-hot)
    - Channel 2: goal position (one-hot)
    """
    ch0 = grid.astype(np.float32)                      # obstacles
    ch1 = np.zeros_like(ch0, dtype=np.float32)
    ch1[start] = 1.0                                   # start one-hot
    ch2 = np.zeros_like(ch0, dtype=np.float32)
    ch2[goal] = 1.0                                    # goal one-hot

    inp = np.stack([ch0, ch1, ch2], axis=0)            # shape (3,10,10)
    return torch.from_numpy(inp).unsqueeze(0)          # shape (1,3,10,10)

def path_to_target_tensor(path):
    """
    Convert path into a 10x10 binary mask for training.
    Path cells = 1, others = 0.
    Output shape: (1,1,10,10)
    """
    target = np.zeros((1,1,10,10), dtype=np.float32)
    for (r,c) in path:
        target[0,0,r,c] = 1.0
    return torch.from_numpy(target)
