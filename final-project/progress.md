# CSC173 Deep Computer Vision Project Progress Report
**Student:** Andrei Jagonia, 2023-0241  
**Date:** 13/12/2026  
**Repository:** [Your GitHub repository URL]  
**Project:** ChessVision — Visual Chessboard State Recognizer


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 1,943 chessboard images processed into 124,352 square tiles |
| Initial Training | ✅ Completed | 15/15 epochs completed; best checkpoint at epoch 13 |
| Baseline Evaluation | ⏳ Pending | Separate baseline comparison not recorded in the notebook |
| Model Fine-tuning | ✅ Completed | Pre-trained MobileNetV3-Small fine-tuned on 13 square classes |
| Test Evaluation | ✅ Completed | 99.17% square accuracy; 66.44% full-board FEN exact match |
| End-to-End Recognition | ✅ Completed | Perspective rectification, square classification, FEN generation, and digital board reconstruction implemented |

## 1. Dataset Progress
- **Total images:** 1,943 chessboard images (124,352 extracted square tiles) from the [Synthetic Chess Board Images dataset](https://www.kaggle.com/datasets/thefamousrat/synthetic-chess-board-images).
- **Train/Val/Test split:** 70%/15%/15% — 1,359/292/292 boards (86,976/18,688/18,688 square tiles). Split by board configuration to prevent data leakage.
- **Classes implemented:** 13 classes — empty square, pawn, rook, knight, bishop, queen, and king for each color (white and black).
- **Preprocessing applied:** OpenCV perspective rectification to 768×768, 8×8 grid slicing with 12-pixel margins, resizing to 96×96 RGB, ImageNet normalization, and training augmentation (rotation, translation, scaling, brightness, contrast, and saturation).

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress
- **Model:** MobileNetV3-Small (ImageNet pre-trained, 1,531,181 trainable parameters).
- **Training configuration:** 15 epochs, batch size 128, AdamW optimizer, initial learning rate 0.001, cross-entropy loss, mixed precision, and early stopping patience of 3.
- **Best checkpoint:** Epoch 13, with 99.20% validation square accuracy.

**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![Accuracy Curve](images/accuracy_curve.png)

**Current Metrics (best checkpoint, epoch 13):**
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Loss | 0.0138 | 0.0234 | 0.0260 |
| Square Accuracy | 99.55% | 99.20% | 99.17% |
| Macro Precision | — | — | 0.9851 |
| Macro Recall | — | — | 0.9847 |
| Macro F1-Score | — | 0.9855 | 0.9849 |
| Full-Board FEN Exact Match | — | 70.89% | 66.44% |

*Note: Square accuracy and macro F1-score are used instead of mAP because the model performs multi-class square classification, not object detection. Dashes indicate metrics not reported in the notebook for that split.*

**Additional evaluation results:**
- 194 of 292 test boards were recognized perfectly; 18,533 of 18,688 test squares were classified correctly.
- All 292 predicted FEN piece placements were syntactically valid. None of the 292 ground-truth synthetic positions passed chess position legality checks, so syntax validity is distinct from chess legality.
- One external chessboard image achieved 79.69% square accuracy (13 incorrect squares) and did not achieve an exact FEN match.
- The exported inference model (6.25 MB) was verified to reproduce the trained model's outputs.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Perspective distortion and piece occlusion | ✅ Mitigation Implemented | Applied four-point homography and padded square crops to retain surrounding piece features |
| Class imbalance (about 50% empty squares) | ⏳ Monitored | Used macro F1-score, per-class metrics, and confusion matrices to assess minority piece classes |
| Similar-looking chess pieces | ⏳ Ongoing | Applied affine and color augmentations; inspected confusion matrices and incorrect predictions |
| Large processed dataset and Colab runtime interruptions | ✅ Mitigation Implemented | Stored processed NumPy arrays and model checkpoints on Google Drive |
| Synthetic-to-external-image generalization | ⏳ Ongoing | Implemented low-confidence square flagging and manual correction; additional real-world testing is needed |
| Illegal synthetic chess positions | ✅ Identified | Evaluated FEN syntax separately from chess position legality |

## 4. Next Steps (Before Final Submission)
- [x] Complete training (15/15 epochs).
- [x] Evaluate the best model on the held-out test set.
- [x] Implement end-to-end recognition, FEN generation, and digital board reconstruction.
- [x] Export and verify the inference model.
- [ ] Perform additional hyperparameter tuning and augmentation experiments, if time permits.
- [ ] Complete a separate baseline comparison (e.g., a classifier trained with a frozen pre-trained backbone).
- [ ] Test on more real-world chessboard photographs and improve full-board exact-match accuracy.
- [ ] Record 5-min demo video.
- [ ] Write complete README.md with results.
