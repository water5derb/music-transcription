#!/usr/bin/env python3
"""
PyTorch Dataset：加载 features/{ID}.npy 与 labels/{ID}.npy，支持按固定长度切片。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def frame_duration_to_frames(duration_sec: float, hop_length: int, sr: int) -> int:
    """将时长（秒）转换为帧数。"""
    return int(duration_sec * sr / hop_length)


class DrumRollDataset(Dataset):
    """
    从 features/{ID}.npy、labels/{ID}.npy 加载，按固定帧数切片。
    每个样本: (features [T, F], labels [T, 5])
    """

    def __init__(
        self,
        data_dir: str,
        segment_frames: int | None = None,
        segment_duration_sec: float | None = None,
        hop_length: int = 512,
        sr: int = 16000,
        stride_frames: int | None = None,
        num_classes: int = 5,
    ):
        """
        Args:
            data_dir: 根目录，内含 features/ 与 labels/
            segment_frames: 每段帧数
            segment_duration_sec: 每段时长（秒）
            stride_frames: 切片步长
            num_classes: 标签维度，默认 5（鼓谱）
        """
        self.data_dir = Path(data_dir)
        self.hop_length = hop_length
        self.sr = sr
        self.num_classes = num_classes

        if segment_frames is not None:
            self.segment_frames = segment_frames
        elif segment_duration_sec is not None:
            self.segment_frames = frame_duration_to_frames(
                segment_duration_sec, hop_length, sr
            )
        else:
            self.segment_frames = None

        self.stride_frames = stride_frames or self.segment_frames or 1

        feat_dir = self.data_dir / "features"
        lab_dir = self.data_dir / "labels"
        if not feat_dir.exists() or not lab_dir.exists():
            raise FileNotFoundError(f"Missing features/ or labels/ in {data_dir}")

        feat_files = sorted(feat_dir.glob("*.npy"))
        self.samples = []  # [(feat_path, lab_path, start, end), ...]

        for fp in feat_files:
            lab_path = lab_dir / fp.name
            if not lab_path.exists():
                continue

            feat = np.load(fp)
            lab = np.load(lab_path)

            if lab.shape[1] != num_classes:
                raise ValueError(
                    f"Label shape {lab.shape} has {lab.shape[1]} classes, expected {num_classes}"
                )
            if feat.shape[0] != lab.shape[0]:
                raise ValueError(
                    f"Feature T={feat.shape[0]} != Label T={lab.shape[0]} for {fp.name}"
                )

            T = feat.shape[0]
            if self.segment_frames is None:
                self.samples.append((str(fp), str(lab_path), 0, T))
            else:
                for start in range(0, max(1, T - self.segment_frames + 1), self.stride_frames):
                    end = min(start + self.segment_frames, T)
                    if end - start >= self.segment_frames // 2:
                        self.samples.append((str(fp), str(lab_path), start, end))

        if not self.samples:
            raise FileNotFoundError(f"No valid samples in {data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        feat_path, lab_path, start, end = self.samples[idx]
        feat = np.load(feat_path)
        lab = np.load(lab_path)

        feat = feat[start:end]
        lab = lab[start:end]

        if self.segment_frames is not None and feat.shape[0] < self.segment_frames:
            pad_len = self.segment_frames - feat.shape[0]
            feat = np.pad(feat, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)
            lab = np.pad(lab, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)

        return {
            "features": torch.from_numpy(feat).float(),
            "labels": torch.from_numpy(lab).float(),
        }


def main():
    parser = argparse.ArgumentParser(description="测试 DrumRollDataset")
    parser.add_argument("data_dir", type=str, default="data/processed_drums", nargs="?")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--stride", type=float, default=None)
    parser.add_argument("--num-classes", type=int, default=5)
    args = parser.parse_args()

    stride_f = None
    if args.stride is not None:
        stride_f = frame_duration_to_frames(args.stride, 512, 16000)

    ds = DrumRollDataset(
        args.data_dir,
        segment_duration_sec=args.duration,
        stride_frames=stride_f,
        num_classes=args.num_classes,
    )
    print(f"Dataset size: {len(ds)}")
    sample = ds[0]
    print(f"Sample: features {sample['features'].shape}, labels {sample['labels'].shape}")


if __name__ == "__main__":
    main()
