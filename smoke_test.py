import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acst_gt_best_model import ACSTGTBestModel
from predict import ACSTGTBestPredictor


def build_synthetic_frames(repo_dir, seed=0):
    rng = np.random.default_rng(seed)
    with open(repo_dir / "preprocessing_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    water_level_cols = metadata["water_level_cols"]
    flow_velocity_cols = metadata["flow_velocity_cols"]
    gate_level_cols = metadata["gate_level_cols"]
    boundary_col = metadata["boundary_col"]

    steps = 288
    t = np.linspace(0.0, 4.0 * np.pi, steps, dtype=np.float32)

    history_data = {}
    for i, col in enumerate(water_level_cols):
        history_data[col] = 2.0 + 0.1 * np.sin(t + i * 0.01) + 0.01 * rng.normal(size=steps)
    for i, col in enumerate(flow_velocity_cols):
        history_data[col] = 0.5 + 0.05 * np.cos(t + i * 0.01) + 0.01 * rng.normal(size=steps)
    for i, col in enumerate(gate_level_cols):
        history_data[col] = 0.3 + 0.2 * np.sin(t * 0.5 + i * 0.2)
    history_data[boundary_col] = 2.5 + 0.15 * np.sin(t * 0.25)

    future_data = {boundary_col: 2.55 + 0.12 * np.sin(t * 0.2 + 0.2)}
    for i, col in enumerate(gate_level_cols):
        future_data[col] = 0.35 + 0.15 * np.sin(t * 0.4 + i * 0.2)

    history_df = pd.DataFrame(history_data)[water_level_cols + flow_velocity_cols + gate_level_cols + [boundary_col]]
    future_df = pd.DataFrame(future_data)[[boundary_col] + gate_level_cols]
    return history_df, future_df


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)

    repo_dir = Path(__file__).resolve().parent
    with open(repo_dir / "model_config.json", "r", encoding="utf-8") as f:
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
    )

    state_dict = torch.load(repo_dir / "best_model.pth", map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print("PASS: model initialized and checkpoint loaded")

    history_df, future_df = build_synthetic_frames(repo_dir)
    with tempfile.TemporaryDirectory() as tmpdir:
        history_csv = Path(tmpdir) / "history.csv"
        future_csv = Path(tmpdir) / "future.csv"
        output_csv = Path(tmpdir) / "predictions.csv"
        history_df.to_csv(history_csv, index=False)
        future_df.to_csv(future_csv, index=False)

        predictor = ACSTGTBestPredictor(checkpoint_dir=repo_dir, device="cpu")
        pred_df = predictor.predict(history_df=history_df, future_df=future_df, output_csv=output_csv)

        assert pred_df.shape == (cfg["pred_len"], cfg["num_nodes"] + 1), pred_df.shape
        assert output_csv.exists(), str(output_csv)
        print("PASS: predict.py executed successfully")
        print(f"PASS: output shape is {pred_df.shape}")

    print("PASS: smoke test completed without raw_data or absolute-path dependencies")


if __name__ == "__main__":
    main()
