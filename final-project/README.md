# ChessVision — Visual Chessboard State Recognizer
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Andrei Jagonia, 2023-0241  
**Semester:** SY: 2026-2027 SEM: 1  
[![Python](https://img.shields.io/badge/Python-3-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)

## Abstract
Transcribing an over-the-board chess position into Forsyth–Edwards Notation (FEN) for digital analysis, puzzle review, and game logging can be tedious and error-prone. ChessVision addresses this problem through a computer vision pipeline that converts angled chessboard images into structured digital positions. The project uses 1,943 synthetic chessboard images from the Synthetic Chess Board Images dataset, yielding 124,352 labeled square crops across 13 classes. OpenCV perspective rectification transforms the board into an 8×8 grid, from which padded square crops are extracted and classified using an ImageNet-pretrained MobileNetV3-Small fine-tuned in PyTorch. The model was trained for 15 epochs on Google Colab using a Tesla T4 GPU, with the best checkpoint selected at epoch 13. On the held-out test set, the classifier achieved 99.17% square accuracy and a macro F1-score of 0.9849, while 66.44% of boards were reconstructed with an exact FEN piece-placement match. The recognition pipeline recorded a mean processing time of 45.28 ms per board over 20 synthetic test images with supplied corners. Evaluation on one external chessboard photograph yielded 79.69% square accuracy, indicating a synthetic-to-real generalization gap. The system integrates perspective correction, square classification, FEN generation, confidence-based review, and digital chessboard reconstruction into a lightweight recognition workflow.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
Manually converting physical chess positions into digital notation requires identifying the piece type, color, and location of every occupied square. This process becomes inconvenient for students, coaches, and chess enthusiasts who want to analyze positions from over-the-board games. ChessVision aims to simplify this task by rectifying angled chessboard images, recognizing the contents of each square, and generating FEN piece placement without requiring an electronic sensor board.

### Objectives
- Develop and train a lightweight computer vision classifier that recognizes 13 chessboard square classes and achieves strong per-square accuracy.
- Implement an end-to-end pipeline for perspective grid rectification, 8×8 tile slicing, preprocessing, classification, FEN generation, and digital board reconstruction.
- Evaluate square-level accuracy, full-board FEN exact-match accuracy, processing time, and performance on an external chessboard image.


## Related Work
- **Chessboard recognition [1]:** Wölflein and Arandjelović (2021) combine geometric board localization with separate CNNs for occupancy and piece recognition to recover chess positions from images.
- **Lightweight CNNs [2]:** Howard et al. (2019) introduce MobileNetV3, an efficient CNN family designed around accuracy and computational cost. MobileNetV3-Small serves as the pretrained backbone for ChessVision.
- **Project approach:** ChessVision uses a single 13-class square classifier, padded square extraction, and FEN reconstruction. It relies on annotated or manually selected corners rather than automatic board localization and includes confidence-based review and manual correction.

## Methodology
### Dataset
- **Source:** [Synthetic Chess Board Images](https://www.kaggle.com/datasets/thefamousrat/synthetic-chess-board-images) by thefamousrat [3].
- **Data:** 1,943 Blender-rendered chessboard images (1280×1280), paired with JSON annotations containing normalized board corners and square-to-piece mappings.
- **Classes:** 13 — empty square and six piece types (pawn, rook, knight, bishop, queen, and king) for each color.
- **Split:** 70/15/15 train/validation/test, grouped by board configuration to prevent overlapping configurations across splits.
- **Preprocessing:** Four-point perspective rectification to a 768×768 board (792×792 including outer padding), 8×8 grid slicing with 12-pixel margins, resizing to 96×96 RGB, and ImageNet normalization.
- **Training augmentation:** Random affine rotation (±7°), translation (up to 3%), scaling (0.95–1.05), and brightness, contrast, and saturation adjustments.

| Dataset Split | Chessboard Images | Square Tiles |
|---------------|------------------:|-------------:|
| Training | 1,359 | 86,976 |
| Validation | 292 | 18,688 |
| Testing | 292 | 18,688 |
| **Total** | **1,943** | **124,352** |


### Architecture
```mermaid
flowchart TD
    A["Angled Chessboard Image + Four Corners"] --> B["OpenCV Perspective Rectification"]
    B --> C["8×8 Grid Slicing with Padding"]
    C --> D["64 RGB Square Crops: 96×96"]
    D --> E["MobileNetV3-Small: 13 Classes"]
    E --> F["Square Predictions and Confidence"]
    F --> G["FEN Piece-Placement Assembly"]
    G --> H["python-chess Board Reconstruction and Validity Check"]
```

- **Backbone:** ImageNet-pretrained MobileNetV3-Small (torchvision), fine-tuned across all layers.
- **Head:** Linear classifier with 13 output classes, replacing the original final classification layer.
- **Model size:** 1,531,181 trainable parameters; exported inference checkpoint of 6.25 MB.
- **Framework:** Python, PyTorch, torchvision, OpenCV, NumPy, scikit-learn, and python-chess.
- **Hardware:** Google Colab, NVIDIA Tesla T4 GPU.
- **FEN generation:** Predictions are assembled from A8 through H1, compressing consecutive empty squares. Non-visual FEN metadata uses the default `w - - 0 1`; it is not inferred from the image.
- **Hyperparameters:** Table below.

| Parameter | Value |
|-----------|-------|
| Input Size | 96×96 RGB |
| Batch Size | 128 |
| Initial Learning Rate | 0.001 |
| Epochs | 15 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Loss Function | Cross-Entropy Loss |
| LR Scheduler | ReduceLROnPlateau (factor 0.5, patience 1) |
| Early Stopping Patience | 3 |
| Mixed Precision | Enabled |
| Best Checkpoint | Epoch 13 |
| Random Seed | 42 |

### Training Code Snippet
Model initialization and training configuration excerpt, condensed from `ChessVision.ipynb`:

```python
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

model = models.mobilenet_v3_small(
    weights=MobileNet_V3_Small_Weights.DEFAULT
)
model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features, 13
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=0.0001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5,
    patience=1, min_lr=1e-6
)
```

The notebook trains for up to 15 epochs using mixed precision, evaluates the validation set after each epoch, and saves the checkpoint with the highest validation square accuracy.

## Experiments & Results
### Metrics
| Model | Square Accuracy | Macro Precision | Macro Recall | Macro F1-Score | FEN Exact Match | Mean Board Latency |
|-------|----------------:|----------------:|-------------:|---------------:|----------------:|-------------------:|
| **Fine-tuned MobileNetV3-Small** | **99.17%** | **0.9851** | **0.9847** | **0.9849** | **66.44%** | **45.28 ms** |

*Classification and FEN metrics are from the held-out synthetic test set; latency is from a separate 20-image synthetic benchmark with supplied corners. No separately trained baseline was recorded.*

**Best checkpoint (epoch 13):**

| Metric | Train | Validation | Test |
|--------|------:|-----------:|-----:|
| Loss | 0.0138 | 0.0234 | 0.0260 |
| Square Accuracy | 99.55% | 99.20% | 99.17% |
| Macro Precision | — | — | 0.9851 |
| Macro Recall | — | — | 0.9847 |
| Macro F1-Score | — | 0.9855 | 0.9849 |
| Full-Board FEN Exact Match | — | 70.89% | 66.44% |

*— indicates a metric that was not calculated for the corresponding split.*

![Training Curve](images/loss_accuracy.png)

**Detailed test evaluation:**

| Metric | Result |
|--------|-------:|
| Correctly Classified Squares | 18,533 / 18,688 |
| Occupancy Accuracy | 99.98% |
| Piece Color Accuracy | 99.83% |
| Piece Type Accuracy | 98.51% |
| Occupied Square Accuracy | 98.35% |
| Empty Square Accuracy | 100.00% |
| Perfectly Recognized Boards | 194 / 292 |
| Average Errors per Board | 0.5308 |
| Syntactically Valid Predicted FENs | 292 / 292 |
| Predicted Positions Passing Legality Checks | 0 / 292 |

*Piece color and type accuracy are evaluated on squares that were both actually occupied and predicted as occupied. FEN exact match refers to piece placement, not the other five FEN fields. None of the synthetic ground-truth positions passed python-chess position validity checks.*

![Confusion Matrix](images/confusion_matrix.png)

![Board Error Distribution](images/board_errors.png)

**Runtime benchmark (20 synthetic test images, Tesla T4):**

| Metric | Result |
|--------|-------:|
| Mean Processing Time | 45.28 ms |
| Median Processing Time | 44.30 ms |
| 95th Percentile | 48.46 ms |
| Sequential Throughput | 22.08 boards/sec |
| Predictions Consistent with Test Evaluation | 20 / 20 |

The benchmark excludes image loading, manual corner selection, and visualization.

**External image evaluation:**

| Metric | Result |
|--------|-------:|
| External Images Tested | 1 |
| Square Accuracy | 79.69% |
| Incorrect Squares | 13 / 64 |
| FEN Exact Match | No |
| Mean Prediction Confidence | 91.66% |

### Demo

**Video:** [Video demo link](https://youtu.be/i03jQLPe4WQ)

![Recognition Demo](images/recognition.png)

*End-to-end recognition using a held-out synthetic chessboard image. All 64 squares were classified correctly and the FEN piece placement matched the annotation.*

**Reconstructed Digital Board:**

![Reconstructed Board](images/reconstructed_board.svg)

![View confidence heatmap](images/external_confidence.png)

**External Chessboard Image:**

![External Recognition Demo](images/external_recognition.png)


## Discussion
- **Strengths:** The fine-tuned classifier achieved 99.17% test square accuracy, with near-perfect occupancy recognition. The lightweight inference model was exported and verified to reproduce the trained model's outputs.
- **Limitations:** Full-board exact match was lower at 66.44% because a single incorrect square changes the entire FEN piece placement. The system requires supplied board corners, and performance on one external photo was lower at 79.69%. Generalization across real chess sets and camera conditions remains unverified.
- **Insights:** Although empty squares were recognized reliably, distinctions between visually similar pieces contributed to errors on occupied squares. The model flags squares with confidence below 90% for review, but some incorrect predictions can still have high confidence. A separate baseline and augmentation ablation were not evaluated, so improvements attributable to fine-tuning or augmentation cannot be quantified.
- **FEN validity:** All predicted placements were syntactically valid, but the synthetic ground-truth positions were themselves invalid under chess rules. Correct piece placement does not guarantee a legal game position.

## Ethical Considerations
- **Bias:** Synthetic images may not represent the range of real chess sets, camera angles, lighting conditions, and backgrounds. Approximately half of the test squares are empty, so macro-averaged metrics are reported alongside overall accuracy.
- **Privacy:** The training dataset consists of synthetic chessboard renders. External photographs may unintentionally include people or private surroundings; use board-focused images and obtain permission when necessary.
- **Misuse:** ChessVision is intended for game recording, puzzle review, and post-game analysis. It should not be used to obtain unauthorized assistance during competitive chess games.
- **Reliability:** Users should verify the reconstructed position before using it for analysis. Confidence scores and syntax checks do not guarantee correctness or chess legality.

## Conclusion
ChessVision successfully implemented a lightweight computer vision pipeline for converting angled chessboard images into FEN piece placements and reconstructed digital boards. The fine-tuned MobileNetV3-Small achieved 99.17% square classification accuracy and 66.44% full-board exact-match accuracy on the synthetic test set, with a mean board processing time of 45.28 ms under the stated benchmark conditions. The 6.25 MB inference checkpoint was exported and verified. Future work includes training on real chessboard photographs, improving full-board recognition through more informative crops or board-level reasoning, and implementing automatic corner detection and a separate baseline comparison.

## Installation

### Prerequisites
- Google Colab account
- Google Drive storage
- Kaggle account and API credentials
- GPU runtime (recommended for training)

### Setup and Execution

1. Clone the CSC173 documentation repository:

   ```bash
   git clone https://github.com/WhaleRed/student-csc173-repository.git
   cd student-csc173-repository/final-project
   ```

   Alternatively, open the notebook directly in Google Colab:

   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WhaleRed/student-csc173-repository/blob/main/final-project/ChessVision.ipynb)

2. Open `ChessVision.ipynb` and select a GPU runtime through
   **Runtime > Change runtime type > T4 GPU**.

3. Run the initial setup cell to install the additional dependencies:

   ```python
   !pip install -q kaggle python-chess
   ```

4. Mount Google Drive and upload your own `kaggle.json`
   API credentials when prompted.

5. Execute the notebook cells in sequence to perform:
   - Dataset acquisition and preparation
   - Perspective rectification and square extraction
   - Model training and fine-tuning
   - Model evaluation
   - FEN generation and digital board reconstruction
   - Inference model export

### Model Checkpoint

The trained inference model is exported to Google Drive at:

`MyDrive/ChessVision/checkpoints/chessvision_inference.pth`

The checkpoint is generated by running the training and model
export sections of the notebook.

**requirements.txt:**
```text
torch>=2.0
torchvision
opencv-python
numpy
pandas
matplotlib
scikit-learn
python-chess
Pillow
tqdm
kaggle
```

The notebook uses Google Colab-specific modules for Drive mounting, uploads, and interactive corner selection. The dependencies above supplement the Colab environment; a standalone local application is not provided.

## References
[1] Wölflein, G., & Arandjelović, O. (2021). [Determining Chess Game State from an Image](https://doi.org/10.3390/jimaging7060094). *Journal of Imaging*, 7(6), 94.  
[2] Howard, A., et al. (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). *IEEE/CVF International Conference on Computer Vision (ICCV).*  
[3] thefamousrat. [Synthetic Chess Board Images](https://www.kaggle.com/datasets/thefamousrat/synthetic-chess-board-images). Kaggle.

## GitHub Pages

Project site: [GitHub Page URL Here](https://whalered.github.io/student-csc173-repository/final-project/)
