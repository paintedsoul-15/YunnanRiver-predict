import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from acst_gt_best_model import ACSTGTBestModel
from dataset import DynamicTimeSliceDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the fixed best ACST-GT model on a prepared dynamic dataset.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing dynamic_dataset.npz")
    parser.add_argument("--checkpoint-dir", type=str, default=".", help="Directory containing model and scaler assets")
    parser.add_argument("--dataset-type", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[36, 72, 144])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def resolve_asset(checkpoint_dir, data_dir, filename):
    checkpoint_candidate = checkpoint_dir / filename
    if checkpoint_candidate.exists():
        return checkpoint_candidate
    data_candidate = data_dir / filename
    if data_candidate.exists():
        return data_candidate
    raise FileNotFoundError(f"Missing required asset: {filename}")


def load_model(checkpoint_dir, device):
    with open(checkpoint_dir / "model_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = ACSTGTBestModel(
        num_nodes=cfg["num_nodes"],
        x_dim=cfg["x_dim"],
        control_dim=cfg["control_dim"],
        static_dim=cfg["static_dim"],
        boundary_dim=cfg["boundary_dim"],
        seq_len=cfg["seq_len"],
        pred_len=cfg["pred_len"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        e_layers=cfg["e_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        future_encoder_layers=cfg.get("future_encoder_layers", 1),
        hist_gate_film_alpha_init=cfg.get("hist_gate_film_alpha_init", 0.05),
        hist_gate_film_alpha_max=cfg.get("hist_gate_film_alpha_max", 1.0),
        print_shape_check=False,
    ).to(device)

    try:
        state_dict = torch.load(checkpoint_dir / "best_model.pth", map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_dir / "best_model.pth", map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def compute_metrics(y_true, y_pred):
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true_flat, y_pred_flat)
    return mae, rmse, mse, r2


def main():
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    data_dir = Path(args.data_dir).resolve()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dynamic_data = np.load(data_dir / "dynamic_dataset.npz", allow_pickle=True)
    with open(resolve_asset(checkpoint_dir, data_dir, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)

    static_r = torch.tensor(np.load(resolve_asset(checkpoint_dir, data_dir, "static_R.npy")), dtype=torch.float32, device=device)
    edge_index = torch.tensor(np.load(resolve_asset(checkpoint_dir, data_dir, "edge_index.npy")), dtype=torch.long, device=device)
    edge_dist = torch.tensor(np.load(resolve_asset(checkpoint_dir, data_dir, "edge_dist.npy")), dtype=torch.float32, device=device)
    scaler_y = scalers["scaler_y"]

    indices_key = "test_indices" if args.dataset_type == "test" else "val_indices"
    dataset = DynamicTimeSliceDataset(
        global_X=dynamic_data["global_X"],
        global_Cg=dynamic_data["global_Cg"],
        global_W=dynamic_data["global_W"],
        global_Y=dynamic_data["global_Y"],
        indices=dynamic_data[indices_key].astype(np.int64),
        history_steps=int(dynamic_data["history_steps"]),
        future_steps=int(dynamic_data["future_steps"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
    )

    model = load_model(checkpoint_dir, device)
    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for x_hist, c_hist, w_hist, c_fut, w_fut, y_last, y_true in loader:
            x_hist = x_hist.to(device)
            c_hist = c_hist.to(device)
            w_hist = w_hist.to(device)
            c_fut = c_fut.to(device)
            w_fut = w_fut.to(device)
            y_last = y_last.to(device)
            y_pred = model(
                x_hist,
                c_hist,
                w_hist,
                c_fut,
                w_fut,
                static_r,
                y_last=y_last,
                edge_index=edge_index,
                edge_dist=edge_dist,
            )
            y_true_all.append(y_true.numpy())
            y_pred_all.append(y_pred.cpu().numpy())

    y_true_all = np.concatenate(y_true_all, axis=0)
    y_pred_all = np.concatenate(y_pred_all, axis=0)

    num_samples, future_steps, num_nodes = y_true_all.shape
    y_true_inv = scaler_y.inverse_transform(y_true_all.reshape(-1, num_nodes)).reshape(num_samples, future_steps, num_nodes)
    y_pred_inv = scaler_y.inverse_transform(y_pred_all.reshape(-1, num_nodes)).reshape(num_samples, future_steps, num_nodes)

    rows = []
    for horizon in args.horizons:
        if horizon > future_steps:
            raise ValueError(f"Horizon {horizon} exceeds future_steps={future_steps}")
        y_true_h = y_true_inv[:, :horizon, :]
        y_pred_h = y_pred_inv[:, :horizon, :]
        mae, rmse, mse, r2 = compute_metrics(y_true_h, y_pred_h)
        rows.append(
            {
                "dataset_type": args.dataset_type,
                "mode": "model",
                "model_dir": str(checkpoint_dir),
                "num_samples": int(num_samples),
                "horizon": int(horizon),
                "MAE": float(mae),
                "RMSE": float(rmse),
                "MSE": float(mse),
                "R2": float(r2),
            }
        )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "prefix_metrics.csv", index=False, encoding="utf-8-sig")
    print(metrics_df.to_string(index=False))
    print(f"Saved metrics to: {output_dir / 'prefix_metrics.csv'}")


if __name__ == "__main__":
    main()
