#!/usr/bin/env python3
"""
CRNN 模型：CNN 前端 + BiGRU/BiLSTM + 多标签 sigmoid 输出。
支持鼓谱转录（output_dim=5）等任务。
"""

import argparse

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """2D 卷积块：Conv -> BN -> ReLU -> MaxPool。pool 仅沿频率轴，保持时间分辨率。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: tuple = (3, 3), pool_size: tuple = (1, 2)):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=(1, 1))
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = nn.functional.relu(x)
        x = self.pool(x)
        return x


class CRNN(nn.Module):
    """
    CRNN for multi-label transcription.
    Input: [B, T, F] -> [B, 1, T, F] conv -> [B, T, C*F'] RNN -> [B, T, output_dim]
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        cnn_channels: list[int] | None = None,
        rnn_hidden: int = 256,
        rnn_layers: int = 2,
        rnn_type: str = "gru",
        dropout: float = 0.3,
    ):
        super().__init__()
        cnn_channels = cnn_channels or [32, 64, 128]
        self.input_dim = input_dim
        self.output_dim = output_dim

        layers = []
        in_ch = 1
        for out_ch in cnn_channels:
            layers.append(ConvBlock(in_ch, out_ch, pool_size=(1, 2)))
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 100, input_dim)
            cnn_out = self.cnn(dummy)
            _, _, t_out, f_out = cnn_out.shape
        self.cnn_out_channels = cnn_channels[-1]
        rnn_input_dim = self.cnn_out_channels * f_out

        RNN = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = RNN(
            rnn_input_dim,
            rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0,
        )
        rnn_out_dim = rnn_hidden * 2

        self.fc = nn.Sequential(
            nn.Linear(rnn_out_dim, rnn_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, F]
        return: [B, T, output_dim]  logits
        """
        x = x.unsqueeze(1)
        x = self.cnn(x)
        B, C, T, F = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T, C * F)
        x, _ = self.rnn(x)
        logits = self.fc(x)
        return logits


def main():
    parser = argparse.ArgumentParser(description="CRNN 模型测试")
    parser.add_argument("--input-dim", type=int, default=80)
    parser.add_argument("--output-dim", type=int, default=5, help="鼓谱为 5")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--time", type=int, default=500)
    args = parser.parse_args()

    model = CRNN(input_dim=args.input_dim, output_dim=args.output_dim, rnn_type="gru")
    x = torch.randn(args.batch, args.time, args.input_dim)
    out = model(x)
    print(f"Input: {x.shape} -> Output: {out.shape}")


if __name__ == "__main__":
    main()
