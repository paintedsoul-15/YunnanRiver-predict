import numpy as np
import torch
from torch.utils.data import Dataset


class DynamicTimeSliceDataset(Dataset):
    """
    Dataset built from a preprocessed dynamic_dataset.npz bundle.

    Expected arrays:
    - global_X: [T, N, 2]
    - global_Cg: [T, 16]
    - global_W: [T, 2]
    - global_Y: [T, N]
    """

    def __init__(self, global_X, global_Cg, global_W, global_Y, indices, history_steps=288, future_steps=288):
        self.global_X = np.asarray(global_X, dtype=np.float32)
        self.global_Cg = np.asarray(global_Cg, dtype=np.float32)
        self.global_W = np.asarray(global_W, dtype=np.float32)
        self.global_Y = np.asarray(global_Y, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.history_steps = int(history_steps)
        self.future_steps = int(future_steps)
        self.num_nodes = int(self.global_X.shape[1])
        self.x_dim = int(self.global_X.shape[2])
        self.control_dim = int(self.global_Cg.shape[1])
        self.w_dim = int(self.global_W.shape[1])
        self.y_dim = int(self.global_Y.shape[1])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start_t = int(self.indices[idx])
        hist_end = start_t + self.history_steps
        fut_end = hist_end + self.future_steps

        x_hist = self.global_X[start_t:hist_end]
        c_hist = self.global_Cg[start_t:hist_end]
        w_hist = self.global_W[start_t:hist_end]
        c_fut = self.global_Cg[hist_end:fut_end]
        w_fut = self.global_W[hist_end:fut_end]
        y_last = self.global_Y[hist_end - 1]
        y_true = self.global_Y[hist_end:fut_end]

        return (
            torch.tensor(x_hist, dtype=torch.float32),
            torch.tensor(c_hist, dtype=torch.float32),
            torch.tensor(w_hist, dtype=torch.float32),
            torch.tensor(c_fut, dtype=torch.float32),
            torch.tensor(w_fut, dtype=torch.float32),
            torch.tensor(y_last, dtype=torch.float32),
            torch.tensor(y_true, dtype=torch.float32),
        )
