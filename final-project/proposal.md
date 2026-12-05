
# CSC173 Deep Computer Vision Project Proposal
**Student:** Andrei Jagonia, 2023-0241  
**Date:** [Submission Date]

## 1. Project Title 
Visual Chessboard State Recognizer: Perspective Grid Rectification, Square Classification, and FEN Generation

## 2. Problem Statement
Transcribing an over-the-board chess position into a digital format such as Forsyth–Edwards Notation (FEN) for engine analysis, puzzle review, or game logging is tedious and error-prone when entered manually. Automated visual digitization helps students, coaches, and chess enthusiasts convert angled chessboard images into structured digital game states without specialized hardware or electronic sensor boards. This project builds a practical two-week computer vision pipeline that warps angled 3D chessboard images into a top-down 8×8 grid, classifies each square's occupancy and piece type, and outputs a valid FEN string alongside a reconstructed digital board.
## 3. Objectives
- Develop and train a lightweight computer vision classifier for chessboard squares that achieves strong per-square accuracy and evaluates full-board FEN exact-match performance.
- Implement a complete end-to-end pipeline covering perspective grid rectification, 8×8 tile slicing, data preprocessing/augmentation, model training, validation, evaluation, and visual FEN board reconstruction.

## 4. Dataset Plan
- Source: Synthetic Chess Board Images (thefamousrat/synthetic-chess-board-images on Kaggle — https://www.kaggle.com/datasets/thefamousrat/synthetic-chess-board-images) photorealistic Blender-rendered angled board images (1280×1280 JPEGs) paired with per-image JSON annotations (corners and config)
- Classes: 13 square classes — Empty square (squares omitted from the JSON config dictionary) plus 6 white piece types and 6 black piece types (Pawn, Rook, Knight, Bishop, Queen, King) defined in piecesTypes.
- Acquisition: Download the dataset in Google Colab via the Kaggle API, parse each image's .json annotation for normalized 4-corner coordinates (corners) and cell-to-piece mappings (config), apply perspective warping and 8×8 slicing to extract square crops, and store clean train/validation/test splits on Google Drive.
## 5. Technical Approach
- Architecture sketch: Angled 3D Chessboard Image (1280×1280) → 4-Point Homography Warp (OpenCV) → 8×8 Grid Slicing (64 Square Crops) → Square Classifier (13 Classes) → FEN String Assembly & Validity Checks → python-chess Board Render
- Model: Fine-tuned lightweight CNN backbone (such as MobileNetV3-Small or ResNet-18) trained on rectified square crops, paired with OpenCV perspective transformation (getPerspectiveTransform / warpPerspective) and python-chess for FEN assembly and board visualization.
- Framework: Python, PyTorch (torchvision), OpenCV (cv2), NumPy, Scikit-learn, and python-chess.
- Hardware: Google Colab

## 6. Expected Challenges & Mitigations
- Challenge: Perspective occlusion on angled 3D renders, where taller pieces (such as Kings and Queens) extend into adjacent squares, plus visual similarity between pieces of the same color.
- Solution: Include slight margin padding around each sliced square tile so taller piece tops are preserved, apply brightness/contrast and subtle shift augmentations, and evaluate both per-square accuracy and full-board FEN exact-match accuracy.
