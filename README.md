# Chessboard State Prediction (Computer Vision Project)

## Overview

This repository implements a complete computer vision pipeline for detecting and classifying chess pieces from a single RGB image.  
The system takes a raw image of a chessboard and returns an **8×8 matrix** representing the board state.

---

## Features

- **Grid Detection:** Automatic detection of the chessboard grid using edge detection and geometric heuristics.
- **Occupancy Classification:** A dedicated **ResNet18** model determines if a square is empty or occupied.
- **Piece Classification:** A fine-tuned **DINOv2** backbone (using **LoRA**) with an **ArcFace** head for robust classification of the 12 piece types.
- **OOD Handling:** Automatic detection of out-of-distribution or occluded squares (Label `13`).

---

## Project Structure

```text
├── submission.py          # Main API entry point (contains predict_board function)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── Project_Report.pdf     # Final report (methodology & experiments)
└── models/
    ├── occ_model.pth      # Occupancy classifier weights
    └── piece_model.pth    # Piece classifier (DINOv2 + LoRA)
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/OranBourak/Chessboard-State-Prediction.git
cd Chessboard-State-Prediction
```

Install dependencies (recommended: virtual environment):

```bash
pip install -r requirements.txt
```

---

## Dataset & Resources

- **Dataset (Google Drive):**  
  [[ LINK ]](https://drive.google.com/drive/folders/1EwYqj1wdeC8v2f4BbrdhPmsez7lQy4K6?usp=drive_link)

---

## Usage (Evaluation API)

The project exposes a single required function in `submission.py`.

### Function Signature

```python
def predict_board(image: np.ndarray) -> torch.Tensor
```

**Input:**

- `numpy.ndarray` of shape `(H, W, 3)` in **RGB** format

**Output:**

- `torch.Tensor` of shape `(8, 8)`
- `dtype=int64`, on **CPU**

---

### Example Run

```python
import cv2
from submission import predict_board

# Load image (OpenCV loads BGR)
image_bgr = cv2.imread("path/to/image.jpg")

# Convert to RGB
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Predict board
board = predict_board(image_rgb)

print("Predicted Board Tensor:")
print(board)
```

---

## Class Mapping

| ID  | Class        | ID  | Class         |
| --- | ------------ | --- | ------------- |
| 0   | White Pawn   | 6   | Black Pawn    |
| 1   | White Rook   | 7   | Black Rook    |
| 2   | White Knight | 8   | Black Knight  |
| 3   | White Bishop | 9   | Black Bishop  |
| 4   | White Queen  | 10  | Black Queen   |
| 5   | White King   | 11  | Black King    |
| 12  | Empty        | 13  | OOD / Unknown |

---

## Methodology

The pipeline operates in three stages:

1. **Grid Extraction**
   - Canny edge detection
   - Hough-like voting for grid lines and corners

2. **Square Extraction**
   - Perspective warp of each of the 64 squares

3. **Hierarchical Inference**
   - Occupancy model filters empty squares
   - Piece classifier (DINOv2 + LoRA + ArcFace) predicts piece type
   - Confidence thresholds handle OOD cases

For full details, see **Project_Report.pdf**.

---
## Training

To retrain the models from scratch, follow the instructions below. The pipeline consists of two separate models trained on different dataset crops.

### 1. Occupancy Model (ResNet18)
This model determines if a square is empty or occupied. It requires a specific dataset structure with **4-channel (RGBA)** images cropped at **150% expansion** (to include context).

* **Dataset Name:** `150_percent_4CH_no_hands`
* **Data Structure:**
    ```text
    150_percent_4CH_no_hands/
    ├── train/
    │   ├── empty/
    │   └── occupied/
    └── val/
        ├── empty/
        └── occupied/
    ```
* **Execution:**
    Run the notebook `occupancy_classifier.ipynb`.
    
    **Key Hyperparameters:**
    * **Architecture:** ResNet18 (First layer modified for 4-channel input)
    * **Input Size:** 64x64
    * **Batch Size:** 64
    * **Loss:** Weighted Cross Entropy

### 2. Piece Classifier (DINOv2 + LoRA + ArcFace)
This model classifies the specific piece type (12 classes). It uses a tighter crop (**0.8x**) to focus on the piece geometry and minimize background noise.

* **Dataset Name:** `80_percent`
* **Data Structure:**
    The dataset must be organized by class folders (standard ImageFolder format):
    ```text
    80_percent/
    ├── train_data/
    │   ├── black_bishop/
    │   ├── black_king/
    │   ├── ... (12 classes)
    │   └── white_rook/
    └── validation_data/
        ├── ... (same structure)
        └── white_rook/
    ```
* **Execution:**
    Run the notebook `Lora_Arcface_triplet.ipynb`.

    **Key Hyperparameters:**
    * **Backbone:** DINOv2 (ViT-S/14) with frozen weights
    * **Fine-tuning:** LoRA (Rank=8, Alpha=16) injected into Attention blocks
    * **Loss:** Combined ArcFace (Margin=0.5) + Triplet Loss (Margin=0.3)
    * **Optimizer:** AdamW (lr=5e-4)
    * **Batch Size:** 64 (using BalancedBatchSampler)
    * **Epochs:** 30
      
## Author

**Oran Bourak**
