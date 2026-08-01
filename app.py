"""
AlexNet Demo — Gradio Web Interface
Two tabs:
  1. Image Classifier  — upload an image, get top-5 ImageNet predictions
  2. Architecture      — explanation text + interactive layer diagram
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import io

from alexnet_pretrained import load_pretrained_alexnet
from imagenet_classes import IMAGENET_CLASSES

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_pretrained_alexnet(num_classes=1000).to(device).eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def classify_image(pil_image):
    if pil_image is None:
        return {}
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    tensor = transform(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
    top5 = torch.topk(probs, 5)
    results = {}
    for prob, idx in zip(top5.values.tolist(), top5.indices.tolist()):
        label = IMAGENET_CLASSES[idx] if idx < len(IMAGENET_CLASSES) else f"class_{idx}"
        results[label] = round(prob, 4)
    return results

# ---------------------------------------------------------------------------
# Architecture diagram
# ---------------------------------------------------------------------------

LAYERS = [
    {"name": "Input\n3×224×224",     "color": "#4a90d9", "w": 1.2},
    {"name": "Conv1\n96×55×55\n11×11, s4", "color": "#e67e22", "w": 1.4},
    {"name": "LRN + Pool\n96×27×27", "color": "#8e44ad", "w": 1.2},
    {"name": "Conv2\n256×27×27\n5×5, s1",  "color": "#e67e22", "w": 1.4},
    {"name": "LRN + Pool\n256×13×13","color": "#8e44ad", "w": 1.2},
    {"name": "Conv3\n384×13×13\n3×3, s1",  "color": "#e67e22", "w": 1.4},
    {"name": "Conv4\n384×13×13\n3×3, s1",  "color": "#e67e22", "w": 1.4},
    {"name": "Conv5\n256×13×13\n3×3, s1",  "color": "#e67e22", "w": 1.4},
    {"name": "MaxPool\n256×6×6",     "color": "#8e44ad", "w": 1.2},
    {"name": "FC1\n4096\nDropout",   "color": "#27ae60", "w": 1.3},
    {"name": "FC2\n4096\nDropout",   "color": "#27ae60", "w": 1.3},
    {"name": "FC3 / Softmax\n1000",  "color": "#c0392b", "w": 1.3},
]

def build_architecture_figure():
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.set_xlim(0, len(LAYERS) * 2.4)
    ax.set_ylim(-1, 4)
    ax.axis("off")
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    box_h = 2.6
    gap = 2.4

    for i, layer in enumerate(LAYERS):
        x = i * gap + 0.2
        y = 0.2
        box_w = layer["w"] * 1.6
        rect = mpatches.FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.08",
            facecolor=layer["color"],
            edgecolor="white",
            linewidth=1.2,
            alpha=0.88,
        )
        ax.add_patch(rect)
        ax.text(
            x + box_w / 2, y + box_h / 2,
            layer["name"],
            ha="center", va="center",
            fontsize=7.2, color="white",
            fontweight="bold",
            multialignment="center",
        )
        # Arrow to next
        if i < len(LAYERS) - 1:
            ax.annotate(
                "",
                xy=(x + box_w + (gap - box_w) * 0.92, y + box_h / 2),
                xytext=(x + box_w + 0.04, y + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.4),
            )

    # Legend
    legend_items = [
        mpatches.Patch(color="#4a90d9", label="Input"),
        mpatches.Patch(color="#e67e22", label="Convolutional"),
        mpatches.Patch(color="#8e44ad", label="Normalization / Pooling"),
        mpatches.Patch(color="#27ae60", label="Fully Connected"),
        mpatches.Patch(color="#c0392b", label="Output"),
    ]
    ax.legend(
        handles=legend_items, loc="upper center",
        bbox_to_anchor=(0.5, -0.08), ncol=5,
        facecolor="#1a1a2e", edgecolor="white",
        labelcolor="white", fontsize=8,
    )
    ax.set_title("AlexNet Architecture", color="white", fontsize=13, pad=10, fontweight="bold")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


EXPLANATION_MD = """
## AlexNet — The Network That Started the Deep Learning Revolution

**Paper:** *ImageNet Classification with Deep Convolutional Neural Networks*
**Authors:** Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton
**Published:** NeurIPS 2012

---

### Why AlexNet Matters

Before AlexNet, the best ImageNet results came from hand-crafted features (SIFT, HOG).
AlexNet won the **ILSVRC 2012** competition by a massive margin — reducing top-5 error from **26 %** to **15.3 %**.
It proved that deep CNNs trained on GPUs could learn visual representations far better than anything manually engineered.

---

### Architecture Overview

| Layer | Type | Output Size | Details |
|-------|------|-------------|---------|
| Input | — | 3 × 224 × 224 | RGB image |
| Conv1 | Convolution | 96 × 55 × 55 | 11×11 kernel, stride 4 |
| LRN1 + Pool1 | Norm + MaxPool | 96 × 27 × 27 | 3×3 pool, stride 2 |
| Conv2 | Convolution | 256 × 27 × 27 | 5×5 kernel, pad 2 |
| LRN2 + Pool2 | Norm + MaxPool | 256 × 13 × 13 | 3×3 pool, stride 2 |
| Conv3 | Convolution | 384 × 13 × 13 | 3×3 kernel, pad 1 |
| Conv4 | Convolution | 384 × 13 × 13 | 3×3 kernel, pad 1 |
| Conv5 | Convolution | 256 × 13 × 13 | 3×3 kernel, pad 1 |
| Pool5 | MaxPool | 256 × 6 × 6 | 3×3 pool, stride 2 |
| FC1 | Fully Connected | 4096 | + Dropout(0.5) |
| FC2 | Fully Connected | 4096 | + Dropout(0.5) |
| FC3 | Fully Connected | 1000 | Softmax output |

**Total parameters: ~61 million**

---

### Key Innovations

**1. ReLU Activations**
AlexNet was the first large-scale network to use Rectified Linear Units (ReLU) instead of sigmoid/tanh.
ReLU trains ~6× faster and avoids the vanishing gradient problem.

**2. GPU Training (Multi-GPU)**
The original model split across two GTX 580 GPUs (3 GB each) using a specific cross-GPU communication pattern.
This made training on 1.2 million images feasible in under a week.

**3. Local Response Normalization (LRN)**
Inspired by lateral inhibition in biological neurons.
Normalizes activations across neighboring feature maps to encourage competition.
*(Later research showed Batch Normalization works better.)*

**4. Overlapping Max Pooling**
Using stride 2 with a 3×3 window instead of non-overlapping pooling reduces overfitting slightly.

**5. Dropout Regularization**
Applied at 50 % in the two fully-connected layers (FC1, FC2).
Forces the network to learn redundant representations, acting as an implicit ensemble.

**6. Data Augmentation**
Random crops, horizontal flips, and PCA-based color jitter expand the effective dataset size dramatically.

---

### Influence

AlexNet directly inspired **VGGNet, GoogLeNet (Inception), ResNet**, and virtually every modern CNN.
The principles it established — ReLU, Dropout, GPU training, data augmentation — remain standard practice today.
"""

# ---------------------------------------------------------------------------
# Gradio app
# ---------------------------------------------------------------------------

with gr.Blocks(
    title="AlexNet Demo",
    theme=gr.themes.Base(
        primary_hue="blue",
        secondary_hue="orange",
        neutral_hue="slate",
    ),
    css="""
    .tab-nav button { font-size: 15px !important; font-weight: 600 !important; }
    #title { text-align: center; margin-bottom: 8px; }
    """,
) as demo:

    gr.Markdown("# AlexNet — ImageNet Classifier\nBuilt from scratch with PyTorch · Pretrained on ImageNet", elem_id="title")

    with gr.Tabs():

        # ── Tab 1: Classifier ──────────────────────────────────────────────
        with gr.TabItem("Image Classifier"):
            gr.Markdown("Upload any image and AlexNet will return the top-5 ImageNet class predictions.")
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Input Image", height=320)
                    classify_btn = gr.Button("Classify", variant="primary")
                with gr.Column(scale=1):
                    label_output = gr.Label(num_top_classes=5, label="Top-5 Predictions")

            classify_btn.click(fn=classify_image, inputs=img_input, outputs=label_output)
            img_input.change(fn=classify_image, inputs=img_input, outputs=label_output)

            gr.Examples(
                examples=[],
                inputs=img_input,
            )

        # ── Tab 2: Architecture ────────────────────────────────────────────
        with gr.TabItem("Architecture & Explanation"):
            arch_img = gr.Image(
                value=build_architecture_figure(),
                label="AlexNet Layer Diagram",
                interactive=False,
                height=280,
            )
            gr.Markdown(EXPLANATION_MD)


if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True)
