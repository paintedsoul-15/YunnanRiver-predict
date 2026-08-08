import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class Trainer:
    """
    Training loop reproduced from the original project for the final ACST-GT model.

    Loss:
    - MSELoss

    Optimizer:
    - Adam

    Learning-rate policy:
    - fixed learning rate, no scheduler in the original final-model training path
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        static_r,
        edge_index,
        edge_dist,
        lr=5e-4,
        weight_decay=1e-4,
        patience=8,
        device="auto",
        save_dir="checkpoints",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.static_r = self._to_tensor(static_r, dtype=torch.float32)
        self.edge_index = self._to_tensor(edge_index, dtype=torch.long)
        self.edge_dist = self._to_tensor(edge_dist, dtype=torch.float32)

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        self.patience = int(patience)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_path = self.save_dir / "best_model.pth"

        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.best_model_state = None

    def _to_tensor(self, value, dtype):
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=dtype)
        return torch.tensor(value, dtype=dtype, device=self.device)

    def _run_epoch(self, data_loader, training=True):
        total_loss = 0.0
        self.model.train(mode=training)
        desc = "Train" if training else "Val"

        progress = tqdm(data_loader, total=len(data_loader), desc=desc, leave=False)
        for x_hist, c_hist, w_hist, c_fut, w_fut, y_last, y_true in progress:
            x_hist = x_hist.to(self.device)
            c_hist = c_hist.to(self.device)
            w_hist = w_hist.to(self.device)
            c_fut = c_fut.to(self.device)
            w_fut = w_fut.to(self.device)
            y_last = y_last.to(self.device)
            y_true = y_true.to(self.device)

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                y_pred = self.model(
                    x_hist,
                    c_hist,
                    w_hist,
                    c_fut,
                    w_fut,
                    self.static_r,
                    y_last=y_last,
                    edge_index=self.edge_index,
                    edge_dist=self.edge_dist,
                )
                loss = self.criterion(y_pred, y_true)
                if training:
                    loss.backward()
                    self.optimizer.step()

            total_loss += loss.item() * x_hist.size(0)
            progress.set_postfix({"loss": f"{loss.item():.6f}"})

        return total_loss / len(data_loader.dataset)

    def fit(self, epochs=50):
        train_losses = []
        val_losses = []

        for epoch in range(1, int(epochs) + 1):
            train_loss = self._run_epoch(self.train_loader, training=True)
            val_loss = self._run_epoch(self.val_loader, training=False)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch [{epoch:03d}/{int(epochs):03d}] | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                torch.save(self.best_model_state, self.best_model_path)
                print(f"  Saved best checkpoint to: {self.best_model_path}")
            else:
                self.patience_counter += 1
                print(f"  No improvement. Early-stop counter: {self.patience_counter}/{self.patience}")
                if self.patience_counter >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        return {
            "model": self.model,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "best_val_loss": self.best_val_loss,
            "best_model_path": str(self.best_model_path),
        }
