# Automatic Drum Transcription

A deep learning project that converts drum recordings into frame-level predictions of percussion events using a convolutional recurrent neural network (CRNN).

## Motivation

As a drummer, I wanted to explore how machine learning could reduce the manual effort required to transcribe drum performances. This project combines audio signal processing, MIDI–audio alignment, and sequence modeling to identify different drum sounds and visualize their timing.

## System Overview

```mermaid
flowchart TD
    A[WAV Audio] --> C[Time-Frequency Feature Extraction]
    A --> B[MIDI-Audio Alignment]
    M[MIDI Annotation] --> B
    B --> D[Frame-Level Drum Labels]
    C --> E[CRNN Training]
    D --> E
    E --> F[Trained Model]
    G[New Audio] --> H[Feature Extraction]
    H --> I[Model Inference]
    F --> I
    I --> J[Drum Roll Visualization]
```

- **MIDI–audio alignment:** A semi-automatic tool provides visual inspection and adjustable timing parameters to synchronize audio recordings and MIDI annotations.
- **Audio preprocessing:** Log-Mel spectrograms or constant-Q transform (CQT) features represent the audio in the time-frequency domain. The preprocessing script also computes frame-to-frame spectral differences.
- **Model architecture:** A CRNN combines three convolutional blocks with a bidirectional GRU (default) or LSTM to capture spectral patterns and temporal dependencies. Frequency-axis pooling preserves the time resolution.
- **Multi-label prediction:** The model predicts five drum classes independently at each time frame, allowing simultaneous drum hits.
- **Evaluation and visualization:** Training reports frame-level precision, recall, and F1. Inference exports predicted probabilities and produces a drum-roll visualization.

## Supported Drum Classes

| Class | MIDI note numbers |
| --- | --- |
| Kick | 35, 36 |
| Snare | 38, 40 |
| Hi-Hat | 42, 44, 46 |
| Crash | 49, 57 |
| Ride | 51, 59 |

## Model Architecture

```text
Audio waveform
      ↓
Time-frequency features
      ↓
CNN (32 → 64 → 128 channels)
      ↓
Bidirectional GRU / LSTM
      ↓
Fully connected layers
      ↓
Five independent drum activation probabilities per frame
```

The default model uses 80 Mel frequency bins, a 16 kHz sampling rate, and a 512-sample hop length (32 ms per frame). Training supports binary cross-entropy and focal loss, with the best checkpoint selected using validation F1.

## Example Output

![Example drum-roll prediction](%E6%96%B0ml%E6%96%B0/outputs/drum_roll.png)

The drum roll represents predicted activity across the five percussion classes over time. This is a qualitative example; quantitative benchmark results are not currently reported here.

## Repository Structure

```text
music-transcription/
├── sample midi/          # Example MIDI annotations
├── sample wav/           # Example audio recordings
├── 新ml新/               # Core transcription pipeline
│   ├── align_tool.py      # Interactive MIDI–audio alignment
│   ├── preprocess.py      # Feature extraction and label generation
│   ├── dataset.py         # PyTorch dataset and segmentation
│   ├── model.py           # CRNN architecture
│   ├── train.py           # Training and validation
│   ├── infer.py           # Inference and visualization
│   ├── config.py          # Configuration
│   ├── requirements.txt  # Dependencies
│   └── outputs/          # Example predictions
└── README.md
```

## Getting Started

### 1. Install dependencies

```bash
git clone https://github.com/water5derb/music-transcription.git
cd music-transcription
cd "新ml新"
python -m pip install -r requirements.txt
```

### 2. Align audio and MIDI

```bash
python align_tool.py "../sample wav/80ex1.wav" "../sample midi/80ex1.mid" -o data/align/80ex1.json --interactive
```

### 3. Generate features and labels

```bash
python preprocess.py "../sample wav/80ex1.wav" "../sample midi/80ex1.mid" -a data/align/80ex1.json -o data/processed_drums
```

Repeat alignment and preprocessing for the recordings used for training.

**Compatibility note:** The current preprocessing script saves two feature channels (`T × F × 2`), whereas the current model and inference script expect a single-channel feature matrix (`T × F`). To reproduce the existing single-channel model, retain the first (spectrogram) channel of each generated feature file before training:

```python
from pathlib import Path
import numpy as np

for path in Path("data/processed_drums/features").glob("*.npy"):
    features = np.load(path)
    if features.ndim == 3 and features.shape[-1] == 2:
        np.save(path, features[..., 0])
```

Run this from the pipeline directory. To retain the temporal-difference channel in training, update the dataset, model, and inference code together.

### 4. Train the model

```bash
python train.py --data-dir data/processed_drums --output-dir checkpoints
```

### 5. Run inference

```bash
python infer.py "../sample wav/80ex1.wav" -c checkpoints/best.pt -o outputs/drum_roll.png --save-roll outputs/drum.npz
```

The inference script requires a compatible trained checkpoint. It saves a PNG visualization and, optionally, an NPZ file containing the prediction probabilities and timestamps.

## Technologies

Python · PyTorch · Librosa · NumPy · PrettyMIDI · Matplotlib

## Future Work

- Integrate temporal-difference features consistently across training and inference.
- Evaluate on recording-level held-out splits and more diverse drum recordings.
- Improve onset detection and recognition of overlapping percussion events.
- Explore conversion from predicted drum events to MIDI and readable drum notation.

## Author

**Ruoshui Tian** — Worcester Polytechnic Institute, Electrical and Computer Engineering

[Personal Website](https://water5derb.github.io/) · [GitHub](https://github.com/water5derb)
