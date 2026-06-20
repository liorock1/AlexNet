# AlexNet — From Scratch in PyTorch

A faithful implementation of the AlexNet convolutional neural network from the landmark 2012 paper, with a web-based GUI for interactive image classification.

> **Paper:** *ImageNet Classification with Deep Convolutional Neural Networks*
> Krizhevsky, Sutskever & Hinton — NeurIPS 2012

---

## Demo

Upload any image and get real-time top-5 ImageNet predictions. A second tab explains the architecture with an interactive layer diagram.

![Architecture Diagram](assets/architecture.png)

---

## Features

- **AlexNet from scratch** — paper-accurate architecture (96/256/384/384/256 filters, Local Response Normalization, Dropout)
- **Pretrained weights** — loads ImageNet-pretrained weights via torchvision for accurate predictions
- **Web GUI** — two-tab Gradio interface: image classifier + architecture explanation
- **No framework magic** — every layer explicitly defined in PyTorch

---

## Project Structure

```
AlexNet/
├── alexnet.py          # AlexNet model (from scratch, paper-accurate)
├── app.py              # Gradio web interface
├── imagenet_classes.py # 1000 ImageNet class labels
├── requirements.txt    # Dependencies
└── README.md
```

---

## Quickstart

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/AlexNet.git
cd AlexNet
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Requires Python 3.9+. GPU is optional — CPU works fine for inference.

### 3. Run the app

```bash
python app.py
```

A browser tab will open at `http://127.0.0.1:7860` automatically.

---

## Architecture

AlexNet consists of 5 convolutional layers followed by 3 fully connected layers (~61M parameters):

| Layer | Type | Output | Details |
|-------|------|--------|---------|
| Input | — | 3 × 224 × 224 | RGB image |
| Conv1 | Conv + ReLU + LRN | 96 × 55 × 55 | 11×11 kernel, stride 4 |
| Pool1 | MaxPool | 96 × 27 × 27 | 3×3, stride 2 |
| Conv2 | Conv + ReLU + LRN | 256 × 27 × 27 | 5×5 kernel, pad 2 |
| Pool2 | MaxPool | 256 × 13 × 13 | 3×3, stride 2 |
| Conv3 | Conv + ReLU | 384 × 13 × 13 | 3×3 kernel, pad 1 |
| Conv4 | Conv + ReLU | 384 × 13 × 13 | 3×3 kernel, pad 1 |
| Conv5 | Conv + ReLU | 256 × 13 × 13 | 3×3 kernel, pad 1 |
| Pool5 | MaxPool | 256 × 6 × 6 | 3×3, stride 2 |
| FC1 | Linear + ReLU | 4096 | Dropout(0.5) |
| FC2 | Linear + ReLU | 4096 | Dropout(0.5) |
| FC3 | Softmax | 1000 | ImageNet classes |

### Key innovations from the paper

| Innovation | Description |
|---|---|
| **ReLU** | First large-scale use — trains ~6× faster than sigmoid/tanh |
| **Local Response Normalization** | Lateral inhibition between feature maps |
| **Dropout (0.5)** | Applied in FC layers to prevent co-adaptation |
| **Overlapping Max Pooling** | 3×3 pool with stride 2 reduces overfitting |
| **Data Augmentation** | Random crops, flips, PCA color jitter |
| **GPU Training** | Originally split across two GTX 580s |

---

## Usage as a Library

```python
from alexnet import AlexNet

# Paper-accurate model (random weights)
model = AlexNet(num_classes=1000)

import torch
x = torch.randn(1, 3, 224, 224)
logits = model(x)  # shape: [1, 1000]

# Pretrained model for inference
from alexnet import load_pretrained_alexnet
pretrained = load_pretrained_alexnet()
pretrained.eval()
```

---

## Requirements

- Python >= 3.9
- PyTorch >= 2.0
- torchvision >= 0.15
- Gradio 4.x (`gradio>=4.0.0,<=4.44.1`)
- huggingface_hub == 0.24.7 *(pinned for Gradio 4 compatibility)*
- matplotlib >= 3.7
- Pillow >= 9.0

Install all with:
```bash
pip install -r requirements.txt
```

---

## Notes on the Implementation

The `AlexNet` class in `alexnet.py` matches the original paper exactly (96 filters in Conv1, 256 in Conv2, etc.). The torchvision pretrained checkpoint uses slightly different channel counts (64/192), so `load_pretrained_alexnet()` returns torchvision's variant for the live demo. The custom class is the paper-accurate reference.

---

## License

MIT
