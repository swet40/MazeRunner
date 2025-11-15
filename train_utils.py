# train_utils.py
import random
import torch
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=500):
        self.buffer = deque(maxlen=capacity)

    def add(self, inp_tensor, target_tensor):
        """
        Store a pair: (input, target)
        Shapes:
            inp_tensor:  (3,10,10)
            target_tensor: (1,10,10)
        """
        self.buffer.append((
            inp_tensor.detach().cpu(),
            target_tensor.detach().cpu()
        ))

    def sample(self, batch_size):
        """
        Returns:
            xs: Tensor (B,3,10,10)
            ys: Tensor (B,1,10,10)
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        
        xs = torch.stack([b[0] for b in batch], dim=0)
        ys = torch.stack([b[1] for b in batch], dim=0)
        
        return xs, ys

    def __len__(self):
        return len(self.buffer)


def train_step(model, optimizer, criterion, xs, ys, device):
    """
    Single training step.
    xs shape: (B,3,10,10)
    ys shape: (B,1,10,10)
    """
    model.train()
    xs = xs.to(device)
    ys = ys.to(device)

    preds = model(xs)
    loss = criterion(preds, ys)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
