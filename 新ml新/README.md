# 鼓谱转录训练 Pipeline（半自动对齐 + CRNN）

基于 MIDI-音频对齐的鼓谱转录：支持半自动人工对齐、log-mel/CQT 特征、CRNN 多标签分类（5 类鼓）。

## 5 类鼓定义

| 索引 | 名称 | MIDI |
|------|------|------|
| 0 | Kick | 35, 36 |
| 1 | Snare | 38, 40 |
| 2 | HiHat | 42, 44, 46 |
| 3 | Crash | 49, 57 |
| 4 | Ride | 51, 59 |

## 环境

```bash
pip install -r requirements.txt
```

## 目录结构

```
.
├── align_tool.py    # 对齐工具：可视化 + 调整 offset/scale，保存 JSON
├── preprocess.py    # 预处理：特征 + drum-roll 标签
├── dataset.py       # PyTorch Dataset
├── model.py         # CRNN 模型
├── train.py         # 训练脚本
├── infer.py         # 推理与 drum-roll 可视化
└── README.md
```

## 使用流程

### 1. 准备数据

- 音频：`drum.wav`（鼓录音）
- MIDI：`drum.mid`（同一首，含 drum 轨道）

### 2. 半自动对齐

```bash
python align_tool.py drum.wav drum.mid -o data/align/drum.json --interactive
```

### 3. 预处理

```bash
python preprocess.py drum.wav drum.mid -a data/align/drum.json -o data/processed_drums
```

输出：
- `data/processed_drums/features/{ID}.npy` -> (T, 80)
- `data/processed_drums/labels/{ID}.npy`   -> (T, 5)

### 4. 训练

```bash
python train.py --data-dir data/processed_drums --output-dir checkpoints
```

### 5. 推理与可视化

```bash
python infer.py drum.wav -c checkpoints/best.pt -o outputs/drum_roll.png --save-roll outputs/drum.npz
```

## 参数说明

| 脚本 | 常用参数 |
|------|----------|
| `preprocess.py` | `-o` 默认 `data/processed_drums` |
| `train.py` | `--data-dir`, `--num-classes` (默认 5) |
| `infer.py` | `--threshold` (默认 0.5), `--num-classes` |
