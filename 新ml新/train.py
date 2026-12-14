#!/usr/bin/env python3
"""
训练脚本：CRNN 鼓谱转录（5 类）。BCEWithLogitsLoss，frame-level 指标。
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import DrumRollDataset, frame_duration_to_frames
from model import CRNN


class FocalLoss(nn.Module):
    """Focal Loss for multi-label。"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


def frame_metrics(
    pred: np.ndarray, target: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Frame-level precision, recall, F1。"""
    pred_b = (pred >= threshold).astype(np.float32)
    target_b = (target >= 0.5).astype(np.float32)
    tp = np.sum(pred_b * target_b)
    fp = np.sum(pred_b * (1 - target_b))
    fn = np.sum((1 - pred_b) * target_b)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for batch in tqdm(loader, desc="Train", leave=False):
        feat = batch["features"].to(device)
        target = batch["labels"].to(device)
        optimizer.zero_grad()
        logits = model(feat)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.append(pred)
        all_targets.append(target.cpu().numpy())

    avg_loss = total_loss / len(loader)
    pred_cat = np.concatenate(all_preds, axis=0)
    target_cat = np.concatenate(all_targets, axis=0)
    metrics = frame_metrics(pred_cat, target_cat)
    return avg_loss, metrics


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for batch in loader:
        feat = batch["features"].to(device)
        target = batch["labels"].to(device)
        logits = model(feat)
        loss = criterion(logits, target)
        total_loss += loss.item()
        pred = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(target.cpu().numpy())

    avg_loss = total_loss / len(loader)
    pred_cat = np.concatenate(all_preds, axis=0)
    target_cat = np.concatenate(all_targets, axis=0)
    metrics = frame_metrics(pred_cat, target_cat)
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="CRNN 鼓谱转录训练")
    parser.add_argument("--data-dir", type=str, default="data/processed_drums")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--segment-duration", type=float, default=5.0)
    parser.add_argument("--stride", type=float, default=None)
    parser.add_argument("--feature-dim", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", type=str, default="bce", choices=["bce", "focal"])
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stride_frames = None
    if args.stride is not None:
        stride_frames = frame_duration_to_frames(args.stride, args.hop_length, args.sr)

    full_ds = DrumRollDataset(
        args.data_dir,
        segment_duration_sec=args.segment_duration,
        stride_frames=stride_frames,
        hop_length=args.hop_length,
        sr=args.sr,
        num_classes=args.num_classes,
    )
    n_val = max(1, int(len(full_ds) * args.val_ratio))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CRNN(
        input_dim=args.feature_dim,
        output_dim=args.num_classes,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss() if args.loss == "bce" else FocalLoss(gamma=args.focal_gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_f1 = 0.0

    for ep in range(args.epochs):
        train_loss, train_m = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_m = eval_epoch(model, val_loader, criterion, device)
        scheduler.step(val_m["f1"])

        log = (
            f"Epoch {ep+1}/{args.epochs} | "
            f"Train loss={train_loss:.4f} P={train_m['precision']:.3f} R={train_m['recall']:.3f} F1={train_m['f1']:.3f} | "
            f"Val loss={val_loss:.4f} P={val_m['precision']:.3f} R={val_m['recall']:.3f} F1={val_m['f1']:.3f}"
        )
        print(log)

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            path = os.path.join(args.output_dir, "best.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "val_f1": best_f1,
                    "num_classes": args.num_classes,
                },
                path,
            )
            print(f"  -> Saved best to {path}")

    print("Training done.")


if __name__ == "__main__":
    main()
