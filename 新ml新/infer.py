#!/usr/bin/env python3
"""
推理脚本：鼓谱转录，输出 drum-roll 可视化（5 类）。
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import CRNN
from preprocess import extract_features

DRUM_LABELS = ["Kick", "Snare", "HiHat", "Crash", "Ride"]


def load_model(
    checkpoint_path: str,
    feature_dim: int = 80,
    output_dim: int = 5,
    device: str = "cpu",
) -> CRNN:
    """加载 CRNN 模型。"""
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = CRNN(input_dim=feature_dim, output_dim=output_dim)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    model = model.to(device)
    model.eval()
    return model


def infer(
    audio_path: str,
    model: CRNN,
    device: torch.device,
    feature_type: str = "mel",
    sr: int = 16000,
    hop_length: int = 512,
    batch_frames: int = 500,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    对音频进行鼓谱转录。
    Returns:
        pred_roll: [T, 5] 预测的 drum-roll (0~1)
        times: 时间轴
        frame_time: 每帧时长
    """
    feat = extract_features(
        audio_path, feature_type=feature_type, sr=sr, hop_length=hop_length
    )
    frame_time = hop_length / sr
    T, F = feat.shape

    all_preds = []
    for start in range(0, T, batch_frames):
        end = min(start + batch_frames, T)
        x = feat[start:end]
        if x.shape[0] < batch_frames:
            pad = np.zeros((batch_frames - x.shape[0], F), dtype=np.float32)
            x = np.concatenate([x, pad], axis=0)
        x_t = torch.from_numpy(x).float().unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x_t)
            pred = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        if end - start < batch_frames:
            pred = pred[: end - start]
        all_preds.append(pred)

    pred_roll = np.concatenate(all_preds, axis=0)
    times = np.arange(pred_roll.shape[0]) * frame_time
    return pred_roll, times, frame_time


def plot_drum_roll(
    roll: np.ndarray,
    times: np.ndarray,
    output_path: str | None = None,
    threshold: float = 0.5,
    title: str = "Drum Roll",
) -> None:
    """可视化 drum-roll，y 轴为 5 类鼓。"""
    roll_b = (roll >= threshold).astype(np.float32)
    n_classes = roll_b.shape[1]
    labels = DRUM_LABELS[:n_classes] if n_classes <= len(DRUM_LABELS) else [str(i) for i in range(n_classes)]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.imshow(
        roll_b.T,
        aspect="auto",
        origin="lower",
        cmap="Blues",
        extent=[times[0], times[-1], 0, n_classes],
    )
    ax.set_yticks(np.arange(n_classes) + 0.5)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Drum Class")
    ax.set_title(title)
    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150)
        print(f"Saved plot to {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="鼓谱转录推理与可视化")
    parser.add_argument("audio", type=str, help="音频路径")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("-o", "--output", type=str, default=None, help="输出图路径")
    parser.add_argument("--feature-dim", type=int, default=80)
    parser.add_argument("--feature-type", type=str, default="mel")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-roll", type=str, default=None, help="保存 pred_roll 为 .npz")
    parser.add_argument("--num-classes", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.feature_dim, args.num_classes, str(device))

    pred_roll, times, _ = infer(
        args.audio,
        model,
        device,
        feature_type=args.feature_type,
        sr=args.sr,
        hop_length=args.hop_length,
    )
    print(f"Predicted drum-roll shape: {pred_roll.shape}")

    if args.save_roll:
        os.makedirs(os.path.dirname(args.save_roll) or ".", exist_ok=True)
        np.savez_compressed(args.save_roll, pred_roll=pred_roll, times=times)
        print(f"Saved roll to {args.save_roll}")

    plot_drum_roll(
        pred_roll,
        times,
        output_path=args.output,
        threshold=args.threshold,
        title=f"Drum Roll: {Path(args.audio).name}",
    )


if __name__ == "__main__":
    main()
