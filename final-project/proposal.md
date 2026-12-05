
# CSC173 Deep Computer Vision Project Proposal
**Student:** Andrei Jagonia, 2023-0241  
**Date:** [Submission Date]

## 1. Project Title 
Visual Chessboard State Recognizer: Perspective Grid Rectification, Square Classification, and FEN Generation

## 2. Problem Statement
Transcribing an over-the-board chess position into a digital format such as Forsyth–Edwards Notation (FEN) for engine analysis, puzzle sharing, or game logging is tedious and error-prone when entered manually.
Automated visual digitization helps students, coaches, and chess enthusiasts quickly convert board images into structured game states without specialized hardware or sensors. 
This project builds a practical computer vision pipeline that rectifies chessboard images into an 8×8 grid, classifies each square, and outputs a valid FEN string alongside a rendered digital board.
## 3. Objectives
- Develop and train a lightweight computer vision classifier for chessboard squares that achieves strong per-square accuracy and evaluates full-board FEN exact-match performance.
- Implement a complete end-to-end pipeline covering perspective grid slicing, data preprocessing/augmentation, model training, validation, evaluation, and visual FEN board reconstruction.

## 4. Dataset Plan
- Source: Chess Positions Dataset (koryakinp/chess-positions on Kaggle — https://www.kaggle.com/datasets/koryakinp/chess-positions); full dataset has 100,000 board images (400×400 px), with a sampled subset (e.g., 5,000 train / 1,000 validation / 1,000 test boards = 448,000 square crops)
- Classes: 13 square classes — Empty square plus 6 white piece types (Pawn, Rook, Knight, Bishop, Queen, King) and 6 black piece types (Pawn, Rook, Knight, Bishop, Queen, King).
- Acquisition: Download the dataset via Kaggle in Google Colab, parse ground-truth FEN labels from filenames into 64 per-square labels, slice each board into 8×8 square tiles, and store splits/checkpoints on Google Drive.
## 5. Technical Approach
- Architecture sketch: Chessboard Image → OpenCV Corner/Border Detection & 4-Point Homography Warp → 8×8 Grid Slicing (64 Square Tiles) → Square Classifier (13 Classes) → FEN String Assembly & Sanity Checks → python-chess Board Render
- Model: Fine-tuned lightweight CNN backbone (such as MobileNetV3-Small or ResNet-18) paired with OpenCV perspective transformation (getPerspectiveTransform / warpPerspective) and python-chess for FEN formatting and visualization.
- Framework: Python, PyTorch (torchvision), OpenCV (cv2), NumPy, Scikit-learn, and python-chess.
- Hardware: Google Colab

## 6. Expected Challenges & Mitigations
- Challenge: Visual similarity among certain pieces (e.g., King vs. Queen, or Bishop vs. Pawn) and subtle perspective/grid-line misalignment across 64 tiles, where a single square error changes the full-board FEN.
- Solution: Apply targeted data augmentations (brightness/contrast jitter, subtle crop/scale variation), inspect confusion matrices and full-board vs. per-square accuracy separately, and add basic chess validity checks (such as verifying king counts) during FEN assembly. 
