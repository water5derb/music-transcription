#!/usr/bin/env python3
"""
半自动人工对齐工具：可视化音频 onset strength 与 MIDI onset，调整 offset/scale 对齐后保存到 JSON。
支持：1) 交互式 matplotlib slider 2) 命令行参数迭代
"""

import argparse
import json
import os
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import numpy as np
import pretty_midi


def load_audio_onset_strength(audio_path: str, sr: int = 16000, hop_length: int = 512) -> tuple:
    """加载音频并计算 onset strength 曲线。"""
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)
    return times, onset_env, len(onset_env)


def get_midi_onsets(midi_path: str) -> np.ndarray:
    """提取 MIDI 中所有 note-on 的时间（秒）。"""
    pm = pretty_midi.PrettyMIDI(midi_path)
    onsets = []
    for inst in pm.instruments:
        for note in inst.notes:
            onsets.append(note.start)
    return np.array(sorted(set(onsets)))


def transform_midi_times(onset_times: np.ndarray, offset: float, scale: float) -> np.ndarray:
    """对齐变换：midi_time' = midi_time * scale + offset"""
    return onset_times * scale + offset


def plot_alignment(
    audio_times: np.ndarray,
    onset_env: np.ndarray,
    midi_onsets_raw: np.ndarray,
    offset: float,
    scale: float,
    title: str = "Alignment Preview",
) -> plt.Figure:
    """绘制对齐预览图：音频 onset strength + MIDI onset 竖线。"""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(audio_times, onset_env, color="steelblue", alpha=0.8, label="Audio Onset Strength")
    midi_aligned = transform_midi_times(midi_onsets_raw, offset, scale)
    # 只显示在音频时间范围内的 MIDI onset
    t_min, t_max = audio_times[0], audio_times[-1]
    for t in midi_aligned:
        if t_min <= t <= t_max:
            ax.axvline(x=t, color="red", alpha=0.6, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Onset Strength")
    ax.set_title(f"{title} | offset={offset:.3f}s, scale={scale:.3f}")
    ax.legend(loc="upper right")
    ax.set_xlim(t_min, t_max)
    plt.tight_layout()
    return fig


def run_interactive(
    audio_path: str,
    midi_path: str,
    output_json: str,
    sr: int = 16000,
    hop_length: int = 512,
    init_offset: float = 0.0,
    init_scale: float = 1.0,
) -> None:
    """交互式 slider 调整 offset/scale，实时刷新图。"""
    times, onset_env, _ = load_audio_onset_strength(audio_path, sr, hop_length)
    midi_onsets = get_midi_onsets(midi_path)

    fig, ax = plt.subplots(figsize=(14, 5))
    plt.subplots_adjust(bottom=0.25)

    # Slider 范围：offset 通常 -5~5s，scale 0.8~1.2
    ax_offset = plt.axes([0.2, 0.1, 0.6, 0.03])
    ax_scale = plt.axes([0.2, 0.05, 0.6, 0.03])
    slider_offset = widgets.Slider(ax_offset, "Offset (s)", -5.0, 5.0, valinit=init_offset, valstep=0.01)
    slider_scale = widgets.Slider(ax_scale, "Scale", 0.8, 1.2, valinit=init_scale, valstep=0.001)

    line_audio, = ax.plot(times, onset_env, color="steelblue", alpha=0.8, label="Audio Onset Strength")
    vlines_ref = []

    def update(_):
        offset = slider_offset.val
        scale = slider_scale.val
        midi_aligned = transform_midi_times(midi_onsets, offset, scale)
        t_min, t_max = times[0], times[-1]
        for vl in vlines_ref:
            vl.remove()
        vlines_ref.clear()
        for t in midi_aligned:
            if t_min <= t <= t_max:
                vl = ax.axvline(x=t, color="red", alpha=0.6, linewidth=0.8)
                vlines_ref.append(vl)
        ax.set_title(f"offset={offset:.3f}s, scale={scale:.3f}")
        fig.canvas.draw_idle()

    slider_offset.on_changed(update)
    slider_scale.on_changed(update)
    update(None)

    ax_save = plt.axes([0.8, 0.05, 0.1, 0.04])
    btn_save = widgets.Button(ax_save, "Save JSON")

    def save_callback(event):
        params = {"offset": float(slider_offset.val), "scale": float(slider_scale.val)}
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)
        print(f"Saved alignment params to {output_json}: {params}")

    btn_save.on_clicked(save_callback)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Onset Strength")
    plt.show()


def run_cli(
    audio_path: str,
    midi_path: str,
    output_json: str,
    offset: float,
    scale: float,
    sr: int = 16000,
    hop_length: int = 512,
    save_plot: str | None = None,
) -> None:
    """命令行模式：指定 offset/scale，生成图并保存 JSON。"""
    times, onset_env, _ = load_audio_onset_strength(audio_path, sr, hop_length)
    midi_onsets = get_midi_onsets(midi_path)

    fig = plot_alignment(times, onset_env, midi_onsets, offset, scale)
    if save_plot:
        fig.savefig(save_plot, dpi=150)
        print(f"Plot saved to {save_plot}")

    params = {"offset": offset, "scale": scale}
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print(f"Saved alignment params to {output_json}: {params}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="半自动 MIDI-音频 对齐工具")
    parser.add_argument("audio", type=str, help="音频文件路径 .wav")
    parser.add_argument("midi", type=str, help="MIDI 文件路径 .mid")
    parser.add_argument("-o", "--output", type=str, default="alignment.json", help="输出 JSON 路径")
    parser.add_argument("--offset", type=float, default=0.0, help="全局 offset (秒)")
    parser.add_argument("--scale", type=float, default=1.0, help="全局 time_scale 倍率")
    parser.add_argument("--interactive", action="store_true", help="使用交互式 slider 模式")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--save-plot", type=str, default=None, help="保存预览图路径")
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        raise FileNotFoundError(f"Audio not found: {args.audio}")
    if not os.path.isfile(args.midi):
        raise FileNotFoundError(f"MIDI not found: {args.midi}")

    if args.interactive:
        run_interactive(
            args.audio,
            args.midi,
            args.output,
            sr=args.sr,
            hop_length=args.hop_length,
            init_offset=args.offset,
            init_scale=args.scale,
        )
    else:
        run_cli(
            args.audio,
            args.midi,
            args.output,
            offset=args.offset,
            scale=args.scale,
            sr=args.sr,
            hop_length=args.hop_length,
            save_plot=args.save_plot,
        )


if __name__ == "__main__":
    main()
