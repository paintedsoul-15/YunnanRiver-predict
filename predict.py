import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acst_gt_best_model import ACSTGTBestModel


class ACSTGTBestPredictor:
    """
    Minimal inference entry for the fixed best ACST-GT model.

    History input:
        (288, 429) = 210 water levels + 210 flow velocities + 8 gate levels + 1 Wusong boundary level
    Future input:
        (288, 9) = 1 future Wusong boundary level + 8 future gate levels
    Output:
        (288, 210) = future 24h water-level prediction for all sections
    """

    def __init__(
        self,
        checkpoint_dir=".",
        model_path="best_model.pth",
        model_config_path="model_config.json",
        scaler_path="scalers.pkl",
        static_r_path="static_R.npy",
        edge_index_path="edge_index.npy",
        edge_dist_path="edge_dist.npy",
        metadata_path="preprocessing_metadata.json",
        device="auto",
    ):
        self.base_dir = Path(checkpoint_dir).resolve()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model_path = self._resolve_path(model_path)
        self.model_config_path = self._resolve_path(model_config_path)
        self.scaler_path = self._resolve_path(scaler_path)
        self.static_r_path = self._resolve_path(static_r_path)
        self.edge_index_path = self._resolve_path(edge_index_path)
        self.edge_dist_path = self._resolve_path(edge_dist_path)
        self.metadata_path = self._resolve_path(metadata_path)

        self._load_model_config()
        self._load_metadata()
        self._load_scalers()
        self._load_graph_tensors()
        self._load_model()

    def _resolve_path(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.base_dir / path

    def _load_model_config(self):
        with open(self.model_config_path, "r", encoding="utf-8") as f:
            self.model_config = json.load(f)

    def _load_metadata(self):
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.section_ids = metadata["section_ids"]
        self.gate_ids = metadata["gate_ids"]
        self.boundary_col = metadata["boundary_col"]
        self.water_level_cols = metadata["water_level_cols"]
        self.flow_velocity_cols = metadata["flow_velocity_cols"]
        self.gate_level_cols = metadata["gate_level_cols"]

        self.history_raw_cols = (
            self.water_level_cols
            + self.flow_velocity_cols
            + self.gate_level_cols
            + [self.boundary_col]
        )
        self.future_raw_cols = [self.boundary_col] + self.gate_level_cols
        self.target_cols = self.water_level_cols

        self.history_steps = int(self.model_config["seq_len"])
        self.future_steps = int(self.model_config["pred_len"])
        self.num_nodes = len(self.section_ids)
        self.x_dim = int(self.model_config["x_dim"])
        self.control_dim = int(self.model_config["control_dim"])
        self.boundary_dim = int(self.model_config["boundary_dim"])

    def _load_scalers(self):
        with open(self.scaler_path, "rb") as f:
            scalers = pickle.load(f)
        self.scaler_x = scalers["scaler_x"]
        self.scaler_cg = scalers["scaler_cg"]
        self.scaler_w = scalers["scaler_w"]
        self.scaler_y = scalers["scaler_y"]

    def _load_graph_tensors(self):
        self.static_r = torch.tensor(np.load(self.static_r_path), dtype=torch.float32, device=self.device)
        self.edge_index = torch.tensor(np.load(self.edge_index_path), dtype=torch.long, device=self.device)
        self.edge_dist = torch.tensor(np.load(self.edge_dist_path), dtype=torch.float32, device=self.device)

    def _load_model(self):
        cfg = self.model_config
        self.model = ACSTGTBestModel(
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
        ).to(self.device)

        try:
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
        except TypeError:
            state_dict = torch.load(self.model_path, map_location=self.device)

        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def _prepare_frame(self, data, expected_cols, expected_shape, input_name):
        if isinstance(data, pd.DataFrame):
            if list(data.columns) != list(expected_cols):
                missing = [col for col in expected_cols if col not in data.columns]
                if missing:
                    raise ValueError(f"{input_name} is missing required columns: {missing[:10]}")
                data = data.loc[:, expected_cols]
            array = data.to_numpy(dtype=np.float32)
        else:
            array = np.asarray(data, dtype=np.float32)

        if array.shape != expected_shape:
            raise ValueError(f"{input_name} shape mismatch, expected {expected_shape}, got {array.shape}")
        return array

    def _build_model_inputs(self, history_array, future_array):
        wl_hist = history_array[:, : self.num_nodes]
        vel_hist = history_array[:, self.num_nodes : 2 * self.num_nodes]
        gate_hist = history_array[:, 2 * self.num_nodes : 2 * self.num_nodes + len(self.gate_level_cols)]
        wusong_hist = history_array[:, -1:]

        x_hist_raw = np.stack([wl_hist, vel_hist], axis=-1)

        gate_hist_delta = np.zeros_like(gate_hist, dtype=np.float32)
        gate_hist_delta[1:] = gate_hist[1:] - gate_hist[:-1]
        c_hist_raw = np.concatenate([gate_hist, gate_hist_delta], axis=1)

        wusong_hist_delta = np.zeros_like(wusong_hist, dtype=np.float32)
        wusong_hist_delta[1:] = wusong_hist[1:] - wusong_hist[:-1]
        w_hist_raw = np.concatenate([wusong_hist, wusong_hist_delta], axis=1)

        wusong_fut = future_array[:, :1]
        gate_fut = future_array[:, 1:]

        gate_fut_delta = np.zeros_like(gate_fut, dtype=np.float32)
        gate_fut_delta[0] = gate_fut[0] - gate_hist[-1]
        gate_fut_delta[1:] = gate_fut[1:] - gate_fut[:-1]
        c_fut_raw = np.concatenate([gate_fut, gate_fut_delta], axis=1)

        wusong_fut_delta = np.zeros_like(wusong_fut, dtype=np.float32)
        wusong_fut_delta[0] = wusong_fut[0] - wusong_hist[-1]
        wusong_fut_delta[1:] = wusong_fut[1:] - wusong_fut[:-1]
        w_fut_raw = np.concatenate([wusong_fut, wusong_fut_delta], axis=1)

        return x_hist_raw, c_hist_raw, w_hist_raw, c_fut_raw, w_fut_raw

    def predict(self, history_df, future_df, output_csv=None):
        history_array = self._prepare_frame(
            history_df,
            self.history_raw_cols,
            (self.history_steps, len(self.history_raw_cols)),
            "history_df",
        )
        future_array = self._prepare_frame(
            future_df,
            self.future_raw_cols,
            (self.future_steps, len(self.future_raw_cols)),
            "future_df",
        )

        x_hist_raw, c_hist_raw, w_hist_raw, c_fut_raw, w_fut_raw = self._build_model_inputs(
            history_array,
            future_array,
        )

        x_hist = self.scaler_x.transform(x_hist_raw.reshape(self.history_steps, -1)).reshape(
            self.history_steps, self.num_nodes, self.x_dim
        )
        c_hist = self.scaler_cg.transform(c_hist_raw)
        w_hist = self.scaler_w.transform(w_hist_raw)
        c_fut = self.scaler_cg.transform(c_fut_raw)
        w_fut = self.scaler_w.transform(w_fut_raw)

        x_hist = torch.tensor(x_hist, dtype=torch.float32, device=self.device).unsqueeze(0)
        c_hist = torch.tensor(c_hist, dtype=torch.float32, device=self.device).unsqueeze(0)
        w_hist = torch.tensor(w_hist, dtype=torch.float32, device=self.device).unsqueeze(0)
        c_fut = torch.tensor(c_fut, dtype=torch.float32, device=self.device).unsqueeze(0)
        w_fut = torch.tensor(w_fut, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            pred_scaled = self.model(
                x_hist,
                c_hist,
                w_hist,
                c_fut,
                w_fut,
                self.static_r,
                edge_index=self.edge_index,
                edge_dist=self.edge_dist,
            )

        pred_scaled = pred_scaled.squeeze(0).cpu().numpy()
        pred_values = self.scaler_y.inverse_transform(pred_scaled)
        pred_df = pd.DataFrame(pred_values, columns=self.target_cols)
        pred_df.insert(0, "step_5min", np.arange(1, self.future_steps + 1))

        if output_csv is not None:
            output_path = Path(output_csv)
            if not output_path.is_absolute():
                output_path = self.base_dir / output_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(output_path, index=False, encoding="utf-8-sig")

        return pred_df


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with the fixed best ACST-GT model.")
    parser.add_argument("--checkpoint-dir", type=str, default=".", help="Directory containing model assets")
    parser.add_argument("--history-csv", type=str, required=True, help="History input CSV with 288 rows")
    parser.add_argument("--future-csv", type=str, required=True, help="Future input CSV with 288 rows")
    parser.add_argument("--output-csv", type=str, required=True, help="Path to save predictions")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()
    predictor = ACSTGTBestPredictor(checkpoint_dir=args.checkpoint_dir, device=args.device)
    history_df = pd.read_csv(args.history_csv)
    future_df = pd.read_csv(args.future_csv)
    pred_df = predictor.predict(history_df=history_df, future_df=future_df, output_csv=args.output_csv)
    print(f"Saved predictions to: {args.output_csv}")
    print(f"Output shape: {pred_df.shape}")


if __name__ == "__main__":
    main()
