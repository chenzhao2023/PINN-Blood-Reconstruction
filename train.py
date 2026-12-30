"""Train on CCTA patches or evaluate an existing checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import PatchDataset
from losses import PressureMetrics, compute_pinn_loss
from model import CoronaryFlowPINN


def load_batch(batch, device):
    return tuple(batch[k].to(device) for k in ("img", "mask", "points_t", "target_t"))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    metrics = PressureMetrics()
    for batch in loader:
        image, mask, coords, target = load_batch(batch, device)
        metrics.update(model(image, mask, coords.flatten(1, 2)), target)
    return metrics.compute()


def train(model, train_loader, val_loader, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    best = math.inf
    path = args.output / "model_best.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = compute_pinn_loss(
                model,
                *load_batch(batch, args.device),
                lambda_data_v=args.velocity_weight,
                lambda_pde=args.pde_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        rmse = evaluate(model, val_loader, args.device)["rmse_p"]
        if not math.isfinite(rmse):
            raise FloatingPointError("Nonfinite validation RMSE")
        scheduler.step(rmse)
        if rmse < best:
            best = rmse
            torch.save(model.state_dict(), path)
        print(f"Epoch {epoch}  validation RMSE={rmse:.5g}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=Path("data/patches"))
    parser.add_argument("--output", type=Path, default=Path("experiments/baseline"))
    parser.add_argument("--weights", type=Path, help="Skip training and evaluate these weights")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--points-per-t", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--velocity-weight", type=float, default=1e5)
    parser.add_argument("--pde-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.points_per_t, args.lr) <= 0:
        parser.error("Epochs, batch size, points per frame and learning rate must be positive.")
    if min(args.velocity_weight, args.pde_weight) < 0:
        parser.error("Loss weights must be nonnegative.")

    def loader(split):
        data = PatchDataset(args.patches, split=split, points_per_t=args.points_per_t)
        return DataLoader(data, batch_size=args.batch_size, shuffle=split == "train")

    torch.manual_seed(2025)
    test = loader("test")
    model = CoronaryFlowPINN().to(args.device)
    path = args.weights
    if path is not None and not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    if path is None:
        path = train(model, loader("train"), loader("val"), args)
    model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
    scores = evaluate(model, test, args.device)
    summary = {k: v if math.isfinite(v) else None for k, v in scores.items()}
    (args.output / "test_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(summary)


if __name__ == "__main__":
    main()
