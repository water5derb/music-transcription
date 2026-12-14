#!/usr/bin/env python3
"""
预处理：根据对齐参数将 MIDI 转为 drum-roll 标签（5 类），音频转为 log-mel/CQT 特征。
输出：features/{ID}.npy (T, F, 2) 两通道 [log-mel/CQT, 时频时序边缘], labels/{ID}.npy (T,5)
"""

import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np
import pretty_midi


# 5 类鼓 MIDI 映射（固定）
DRUM_MIDI_MAP = {
    0: [35, 36],       # Kick
    1: [38, 40],       # Snare
    2: [42, 44, 46],   # HiHat (closed/pedal/open)
    3: [49, 57],       # Crash
    4: [51, 59],       # Ride
}
PITCH_TO_CLASS = {}
for cls_idx, pitches in DRUM_MIDI_MAP.items():
    for p in pitches:
        PITCH_TO_CLASS[p] = cls_idx

NUM_DRUM_CLASSES = 5

DEFAULT_SR = 16000
DEFAULT_HOP_LENGTH = 512
DEFAULT_N_MELS = 80
DEFAULT_N_FFT = 2048
DEFAULT_FMIN = 30
DEFAULT_FMAX = 8000
DEFAULT_N_BINS = 84
DEFAULT_BINS_PER_OCTAVE = 12

MIN_HIT_FRAMES = 2  # 每个 hit 至少持续 1~2 帧


def load_alignment_params(json_path: str) -> dict:
    """加载对齐参数。"""
    with open(json_path, "r", encoding="utf-8") as f:
        params = json.load(f)
    return {"offset": params.get("offset", 0.0), "scale": params.get("scale", 1.0)}


def midi_time_to_frame(t: float, hop_length: int, sr: int) -> int:
    """将秒转换为帧索引。"""
    return int(round(t * sr / hop_length))


def midi_to_drum_roll(
    midi_path: str,
    n_frames: int,
    hop_length: int,
    sr: int,
    offset: float,
    scale: float,
    min_hit_frames: int = MIN_HIT_FRAMES,
) -> np.ndarray:
    """
    将 MIDI 转为 drum-roll [T, 5]。
    - 优先读取 inst.is_drum=True 的轨道
    - 按 alignment offset/scale 对齐时间
    - 每个 hit 至少持续 min_hit_frames 帧
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    drum_roll = np.zeros((n_frames, NUM_DRUM_CLASSES), dtype=np.float32)

    def transform(t: float) -> float:
        return t * scale + offset

    # 优先 drum 轨道，否则所有轨道
    drum_instruments = [i for i in pm.instruments if i.is_drum]
    insts = drum_instruments if drum_instruments else pm.instruments

    for inst in insts:
        for note in inst.notes:
            cls_idx = PITCH_TO_CLASS.get(note.pitch)
            if cls_idx is None:
                continue

            start = transform(note.start)
            end = transform(note.end)
            frame_start = midi_time_to_frame(start, hop_length, sr)
            frame_end = midi_time_to_frame(end, hop_length, sr)

            frame_start = max(0, min(frame_start, n_frames - 1))
            frame_end = max(0, min(frame_end, n_frames - 1))

            span = max(min_hit_frames, frame_end - frame_start + 1)
            frame_end = min(frame_start + span - 1, n_frames - 1)

            drum_roll[frame_start : frame_end + 1, cls_idx] = 1.0

    return drum_roll


def extract_features(
    audio_path: str,
    feature_type: str = "mel",
    sr: int = DEFAULT_SR,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    fmin: float = DEFAULT_FMIN,
    fmax: float = DEFAULT_FMAX,
    n_bins: int = DEFAULT_N_BINS,
    bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
) -> np.ndarray:
    """
    提取音频特征 [T, F]。
    feature_type: "mel" -> log-mel, "cqt" -> log-CQT
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)

    if feature_type.lower() == "mel":
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, hop_length=hop_length, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        return log_mel.T  # [T, F]

    if feature_type.lower() == "cqt":
        cqt = librosa.cqt(
            y, sr=sr, hop_length=hop_length, n_bins=n_bins, bins_per_octave=bins_per_octave
        )
        log_cqt = librosa.power_to_db(np.abs(cqt) ** 2, ref=np.max)
        return log_cqt.T  # [T, F]

    raise ValueError(f"Unknown feature_type: {feature_type}, use 'mel' or 'cqt'")


def run_preprocess(
    audio_path: str,
    midi_path: str,
    alignment_json: str,
    output_dir: str,
    feature_type: str = "mel",
    sr: int = DEFAULT_SR,
    hop_length: int = DEFAULT_HOP_LENGTH,
    **feature_kwargs,
) -> dict:
    """
    执行完整预处理，保存为：
      output_dir/features/{ID}.npy   -> (T, F, 2)  ch0=log-mel/CQT, ch1=temporal edge
      output_dir/labels/{ID}.npy     -> (T, 5)
      output_dir/meta/{ID}.json      -> 可选
    """
    params = load_alignment_params(alignment_json)
    offset, scale = params["offset"], params["scale"]

    feat = extract_features(
        audio_path,
        feature_type=feature_type,
        sr=sr,
        hop_length=hop_length,
        **feature_kwargs,
    )
    n_frames = feat.shape[0]

    # Second channel: temporal edge detection in time-frequency space (frame-to-frame diff).
    edge = np.diff(feat, axis=0, prepend=feat[0:1])
    feat = np.stack([feat, edge], axis=-1)  # [T, F, 2]

    drum_roll = midi_to_drum_roll(
        midi_path, n_frames, hop_length, sr, offset, scale
    )

    base_name = Path(audio_path).stem

    feat_dir = Path(output_dir) / "features"
    lab_dir = Path(output_dir) / "labels"
    meta_dir = Path(output_dir) / "meta"
    feat_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    feat_path = feat_dir / f"{base_name}.npy"
    label_path = lab_dir / f"{base_name}.npy"
    meta_path = meta_dir / f"{base_name}.json"

    np.save(feat_path, feat)
    np.save(label_path, drum_roll)

    meta = {
        "audio": str(audio_path),
        "midi": str(midi_path),
        "alignment_json": str(alignment_json),
        "feature_type": feature_type,
        "sr": sr,
        "hop_length": hop_length,
        "offset": offset,
        "scale": scale,
        "features_shape": list(feat.shape),
        "labels_shape": list(drum_roll.shape),
        "feature_kwargs": feature_kwargs,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved features: {feat_path} | {feat.shape}")
    print(f"Saved labels  : {label_path} | {drum_roll.shape}")
    print(f"Saved meta    : {meta_path}")

    return {
        "features": str(feat_path),
        "labels": str(label_path),
        "meta": str(meta_path),
    }


def main():
    parser = argparse.ArgumentParser(description="预处理：生成 drum 特征与标签")
    parser.add_argument("audio", type=str, help="音频路径")
    parser.add_argument("midi", type=str, help="MIDI 路径")
    parser.add_argument("-a", "--alignment", type=str, default="alignment.json", help="对齐 JSON")
    parser.add_argument("-o", "--output-dir", type=str, default="data/processed_drums")
    parser.add_argument("--feature", type=str, default="mel", choices=["mel", "cqt"])
    parser.add_argument("--sr", type=int, default=DEFAULT_SR)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--n-mels", type=int, default=DEFAULT_N_MELS)
    parser.add_argument("--n-fft", type=int, default=DEFAULT_N_FFT)
    parser.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        raise FileNotFoundError(f"Audio not found: {args.audio}")
    if not os.path.isfile(args.midi):
        raise FileNotFoundError(f"MIDI not found: {args.midi}")
    if not os.path.isfile(args.alignment):
        raise FileNotFoundError(f"Alignment JSON not found: {args.alignment}")

    run_preprocess(
        args.audio,
        args.midi,
        args.alignment,
        args.output_dir,
        feature_type=args.feature,
        sr=args.sr,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        n_bins=args.n_bins,
    )


if __name__ == "__main__":
    main()
