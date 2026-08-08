import argparse
import json
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from acst_gt_best_model import ACSTGTBestModel
from dataset import DynamicTimeSliceDataset
from trainer import Trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train the fixed best ACST-GT model from a prepared data bundle.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing dynamic_dataset.npz and graph files")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save checkpoints and training artifacts")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--boundary-dim", type=int, default=2)
    parser.add_argument("--future-encoder-layers", type=int, default=1)
    parser.add_argument("--model-d-model", type=int, default=128)
    parser.add_argument("--model-n-heads", type=int, default=4)
    parser.add_argument("--model-e-layers", type=int, default=2)
    parser.add_argument("--hist-gate-film-alpha-init", type=float, default=0.05)
    parser.add_argument("--hist-gate-film-alpha-max", type=float, default=1.0)
    return parser.parse_args()


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def copy_if_exists(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        shutil.copy2(src, dst)
        return True
    return False


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = data_dir / "dynamic_dataset.npz"
    static_r_path = data_dir / "static_R.npy"
    edge_index_path = data_dir / "edge_index.npy"
    edge_dist_path = data_dir / "edge_dist.npy"
    scaler_path = data_dir / "scalers.pkl"
    metadata_path = data_dir / "preprocessing_metadata.json"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset bundle: {dataset_path}")

    dynamic_data = np.load(dataset_path, allow_pickle=True)
    global_X = dynamic_data["global_X"]
    global_Cg = dynamic_data["global_Cg"]
    global_W = dynamic_data["global_W"]
    global_Y = dynamic_data["global_Y"]
    history_steps = int(dynamic_data["history_steps"])
    future_steps = int(dynamic_data["future_steps"])
    dataset_boundary_dim = int(dynamic_data["w_dim"]) if "w_dim" in dynamic_data.files else int(global_W.shape[1])

    if dataset_boundary_dim != args.boundary_dim:
        raise ValueError(
            f"Dataset boundary_dim={dataset_boundary_dim} does not match --boundary-dim={args.boundary_dim}."
        )

    train_indices = dynamic_data["train_indices"].astype(np.int64)
    val_indices = dynamic_data["val_indices"].astype(np.int64)

    if args.train_limit > 0:
        train_indices = train_indices[: args.train_limit]
    if args.val_limit > 0:
        val_indices = val_indices[: args.val_limit]

    train_dataset = DynamicTimeSliceDataset(
        global_X=global_X,
        global_Cg=global_Cg,
        global_W=global_W,
        global_Y=global_Y,
        indices=train_indices,
        history_steps=history_steps,
        future_steps=future_steps,
    )
    val_dataset = DynamicTimeSliceDataset(
        global_X=global_X,
        global_Cg=global_Cg,
        global_W=global_W,
        global_Y=global_Y,
        indices=val_indices,
        history_steps=history_steps,
        future_steps=future_steps,
    )

    pin_memory = args.device in {"auto", "cuda"}
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    static_r = np.load(static_r_path)
    edge_index = np.load(edge_index_path)
    edge_dist = np.load(edge_dist_path)

    model_config = {
        "model_variant": "transformer_graph_flatten_film_no_future_film_residual_hist_gate_film",
        "model_type": "transformer_graph_flatten_film_no_future_film_residual_hist_gate_film",
        "model_name": "transformer_graph_flatten_film_no_future_film_residual_hist_gate_film",
        "prediction_mode": "absolute",
        "boundary_dim": args.boundary_dim,
        "future_encoder_type": "gru",
        "future_encoder_layers": args.future_encoder_layers,
        "num_nodes": int(global_Y.shape[1]),
        "x_dim": int(global_X.shape[2]),
        "control_dim": int(global_Cg.shape[1]),
        "static_dim": int(static_r.shape[1]),
        "d_model": args.model_d_model,
        "seq_len": history_steps,
        "pred_len": future_steps,
        "n_heads": args.model_n_heads,
        "e_layers": args.model_e_layers,
        "dim_feedforward": 4 * args.model_d_model,
        "dropout": 0.1,
        "use_historical_control_film": True,
        "historical_control_film_mode": "residual_identity",
        "hist_gate_film_alpha_init": args.hist_gate_film_alpha_init,
        "hist_gate_film_alpha_max": args.hist_gate_film_alpha_max,
        "hist_gate_film_alpha_type": "channel",
        "use_hydraulic_graph_conv": True,
        "use_future_film": False,
        "use_patch": False,
        "use_graph_first_flatten": True,
        "transformer_input_shape_design": "[B, T, d_model] after graph flatten",
        "graph_module": "HydraulicTimeStepGraphConv",
        "future_decoder": "simple_additive_future_decoder",
        "ablation_name": "residual_identity_historical_gate_film",
        "graph_state_projection_mode": "full_flatten",
        "node_state_bottleneck_dim": 48,
    }

    save_json(output_dir / "model_config.json", model_config)
    save_json(output_dir / "train_config.json", vars(args))

    model = ACSTGTBestModel(
        num_nodes=model_config["num_nodes"],
        x_dim=model_config["x_dim"],
        control_dim=model_config["control_dim"],
        static_dim=model_config["static_dim"],
        boundary_dim=model_config["boundary_dim"],
        seq_len=model_config["seq_len"],
        pred_len=model_config["pred_len"],
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        e_layers=model_config["e_layers"],
        dim_feedforward=model_config["dim_feedforward"],
        dropout=model_config["dropout"],
        future_encoder_layers=model_config["future_encoder_layers"],
        hist_gate_film_alpha_init=model_config["hist_gate_film_alpha_init"],
        hist_gate_film_alpha_max=model_config["hist_gate_film_alpha_max"],
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        static_r=static_r,
        edge_index=edge_index,
        edge_dist=edge_dist,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=args.device,
        save_dir=output_dir,
    )
    train_result = trainer.fit(epochs=args.epochs)

    np.save(output_dir / "train_losses.npy", np.asarray(train_result["train_losses"], dtype=np.float32))
    np.save(output_dir / "val_losses.npy", np.asarray(train_result["val_losses"], dtype=np.float32))

    run_metadata = {
        "best_val_loss": float(train_result["best_val_loss"]),
        "best_model_path": str(output_dir / "best_model.pth"),
        "model_total_params": int(sum(p.numel() for p in model.parameters())),
        "model_variant": model_config["model_variant"],
        "seed": int(args.seed),
        "optimizer": "Adam",
        "loss_function": "MSELoss",
        "lr_schedule": "none",
    }
    save_json(output_dir / "run_metadata.json", run_metadata)

    # Copy the assets required by predict.py so the training output can be used directly for inference.
    copied = {
        "scalers.pkl": copy_if_exists(scaler_path, output_dir / "scalers.pkl"),
        "preprocessing_metadata.json": copy_if_exists(metadata_path, output_dir / "preprocessing_metadata.json"),
        "static_R.npy": copy_if_exists(static_r_path, output_dir / "static_R.npy"),
        "edge_index.npy": copy_if_exists(edge_index_path, output_dir / "edge_index.npy"),
        "edge_dist.npy": copy_if_exists(edge_dist_path, output_dir / "edge_dist.npy"),
    }
    save_json(output_dir / "copied_assets.json", copied)

    print(f"Saved best checkpoint to: {output_dir / 'best_model.pth'}")
    print(f"Best validation loss: {train_result['best_val_loss']:.6f}")


if __name__ == "__main__":
    main()
