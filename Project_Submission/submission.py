import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import numpy as np
import cv2
import math
import os
from sklearn.cluster import KMeans

# ==========================================
# 1. Model Definitions (LoRA, ArcFace, DINO)
# ==========================================

class LoRALayer(nn.Module):
    def __init__(self, linear_layer, rank, alpha, dropout):
        super().__init__()
        self.linear = linear_layer
        self.rank = rank
        self.alpha = alpha
        self.lora_a = nn.Parameter(torch.zeros(linear_layer.in_features, rank))
        self.lora_b = nn.Parameter(torch.zeros(rank, linear_layer.out_features))
        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / rank

        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x):
        result = self.linear(x)
        lora_result = (self.dropout(x) @ self.lora_a @ self.lora_b) * self.scaling
        return result + lora_result

def inject_lora(model, rank=8, alpha=16, dropout=0.05):
    for i, block in enumerate(model.blocks):
        original_qkv = block.attn.qkv
        model.blocks[i].attn.qkv = LoRALayer(original_qkv, rank, alpha, dropout)
    return model

class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50, easy_margin=False):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.s = s
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
        self.easy_margin = easy_margin

    def forward(self, input, label=None):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        if label is None:
            return cosine * self.s
        return cosine * self.s

class DinoClassifierLoRA(nn.Module):
    def __init__(self, num_classes):
        super(DinoClassifierLoRA, self).__init__()
        # Loads DINOv2 from torch hub. Requires internet access on first run.
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')

        # Inject LoRA
        inject_lora(self.backbone, rank=8, alpha=16, dropout=0.05)

        # Embed Head
        self.embed_head = nn.Sequential(
            nn.Linear(384, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128)
        )

        # ArcFace Head
        self.arcface = ArcMarginProduct(in_features=128, out_features=num_classes)

    def forward_features(self, x):
        features = self.backbone(x)
        embeddings = self.embed_head(features)
        return embeddings

    def forward(self, x, labels=None):
        features = self.backbone(x)
        embeddings = self.embed_head(features)
        logits = self.arcface(embeddings, labels)
        return logits

# ==========================================
# 2. Helper Functions (Grid & Crop)
# ==========================================

def find_grid_intersections(img_bgr):
    if img_bgr is None: raise ValueError("Image is None")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    vertical_projection = np.sum(edges, axis=0)
    horizontal_projection = np.sum(edges, axis=1)

    def find_peaks(projection, num_lines=9, min_distance=20):
        indices = np.argsort(projection)[::-1]
        peaks = []
        for idx in indices:
            if len(peaks) >= num_lines: break
            is_far_enough = True
            for existing_peak in peaks:
                if abs(idx - existing_peak) < min_distance:
                    is_far_enough = False; break
            if is_far_enough: peaks.append(idx)
        return sorted(peaks)

    min_dist_w = width // 12
    min_dist_h = height // 12
    x_lines = find_peaks(vertical_projection, num_lines=9, min_distance=min_dist_w)
    y_lines = find_peaks(horizontal_projection, num_lines=9, min_distance=min_dist_h)

    if len(x_lines) != 9 or len(y_lines) != 9:
         # Minimal fallback if lines aren't perfect, though raising error is safer for OOD
         if len(x_lines) < 2 or len(y_lines) < 2: raise ValueError("Failed to detect grid lines")

    points_grid = np.zeros((9, 9, 2), dtype=np.float32)
    for i, y in enumerate(y_lines):
        for j, x in enumerate(x_lines):
            points_grid[i, j] = [x, y]

    points_flat = points_grid.reshape(-1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
    refined_points_flat = cv2.cornerSubPix(gray, points_flat.copy(), (9, 9), (-1, -1), criteria)
    return refined_points_flat.reshape(9, 9, 2)

def get_perspective_matrix(grid_points, row, col, square_size, expansion_factor):
    final_size = int(square_size * (1 + expansion_factor))
    pad = int(square_size * (expansion_factor / 2))

    dst_pts = np.array([
        [pad, pad],
        [pad + square_size - 1, pad],
        [pad + square_size - 1, pad + square_size - 1],
        [pad, pad + square_size - 1]
    ], dtype=np.float32)

    p1 = grid_points[row, col]
    p2 = grid_points[row, col+1]
    p3 = grid_points[row+1, col+1]
    p4 = grid_points[row+1, col]
    src_pts = np.array([p1, p2, p3, p4], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return M, final_size, pad

def extract_square_4ch(image, grid_points, row, col, square_size=64, expansion_factor=1.5):
    M, final_size, pad = get_perspective_matrix(grid_points, row, col, square_size, expansion_factor)
    warped_bgr = cv2.warpPerspective(image, M, (final_size, final_size),
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    mask_layer = np.zeros((final_size, final_size), dtype=np.uint8)
    mask_layer[pad : pad + square_size, pad : pad + square_size] = 255
    bgra = np.dstack((warped_bgr, mask_layer))
    return bgra

def extract_square_rgb(image, grid_points, row, col, square_size=64, expansion_factor=0.8):
    M, final_size, _ = get_perspective_matrix(grid_points, row, col, square_size, expansion_factor)
    warped_bgr = cv2.warpPerspective(image, M, (final_size, final_size),
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return warped_bgr

# ==========================================
# 3. Main Chess System Class
# ==========================================

class ChessSystem:
    def __init__(self, occ_path, cls_path):
        # We allow CUDA if available for inference, but output must be on CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Mapping as per project requirements
        # White: 0-5, Black: 6-11, Empty: 12, OOD: 13
        self.name_to_id = {
            'white_pawn': 0, 'white_rook': 1, 'white_knight': 2, 'white_bishop': 3, 'white_queen': 4, 'white_king': 5,
            'black_pawn': 6, 'black_rook': 7, 'black_knight': 8, 'black_bishop': 9, 'black_queen': 10, 'black_king': 11,
            'Empty': 12, 'OOD': 13
        }

        # Load Occupancy Model
        self.occ_model, self.occ_mean, self.occ_std, self.occ_size = self._load_occupancy_model(occ_path)

        # Load Classifier Model
        self.cls_model, self.class_names, self.cls_mean, self.cls_std = self._load_classifier_model(cls_path)

        # Transforms
        self.occ_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.occ_size, self.occ_size)),
            transforms.ToTensor(),
            transforms.Normalize(self.occ_mean, self.occ_std)
        ])

        self.cls_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(self.cls_mean, self.cls_std)
        ])

    def _load_occupancy_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint['state_dict']
        mean = checkpoint.get('mean', [0.5, 0.5, 0.5, 0.5])
        std = checkpoint.get('std', [0.5, 0.5, 0.5, 0.5])
        input_size = checkpoint.get('input_size', 128)
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(state_dict)
        model.to(self.device).eval()
        return model, mean, std, input_size

    def _load_classifier_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        class_names = checkpoint['class_names']
        mean = checkpoint.get('mean', [0.485, 0.456, 0.406])
        std = checkpoint.get('std', [0.229, 0.224, 0.225])

        model = DinoClassifierLoRA(num_classes=len(class_names))
        model.load_state_dict(checkpoint['state_dict'])
        model.to(self.device).eval()

        return model, class_names, mean, std

    def _analyze_visual_outliers(self, img_bgr, grid_points, candidate_indices):
        """ Visual sanity check for empty squares using KMeans/Blur/Edges """
        if len(candidate_indices) < 5:
            return []

        features = []
        valid_indices_map = []
        blur_scores = []
        edge_scores = []

        for idx in candidate_indices:
            row, col = divmod(idx, 8)
            sq_bgr = extract_square_rgb(img_bgr, grid_points, row, col, square_size=64, expansion_factor=0.0)
            h, w = sq_bgr.shape[:2]
            center_crop = sq_bgr # Using full square for stats

            # Color (LAB)
            lab = cv2.cvtColor(center_crop, cv2.COLOR_BGR2LAB)
            mean_color = np.mean(lab, axis=(0, 1))

            # Blur & Edges
            gray = cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY)
            blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges) / 255.0

            features.append(mean_color)
            blur_scores.append(blur_val)
            edge_scores.append(edge_density)
            valid_indices_map.append(idx)

        features = np.array(features)
        blur_scores = np.array(blur_scores)
        edge_scores = np.array(edge_scores)
        outliers = set()

        median_blur = np.median(blur_scores)
        blur_threshold = median_blur * 0.25
        for i, val in enumerate(blur_scores):
            if val < blur_threshold:
                outliers.add(valid_indices_map[i])

        median_edges = np.median(edge_scores)
        edge_threshold = median_edges * 0.25
        for i, val in enumerate(edge_scores):
            if val < edge_threshold:
                outliers.add(valid_indices_map[i])

        try:
            kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
            labels = kmeans.fit_predict(features)
            centers = kmeans.cluster_centers_
            distances = np.linalg.norm(features - centers[labels], axis=1)
            
            for cluster_id in range(2):
                cluster_mask = (labels == cluster_id)
                if not np.any(cluster_mask): continue
                cluster_dists = distances[cluster_mask]
                mu, sigma = np.mean(cluster_dists), np.std(cluster_dists)
                thresh = mu + (3.5 * sigma) + 10.0
                
                local_indices = np.where(cluster_mask)[0]
                for local_idx in local_indices:
                    if distances[local_idx] > thresh:
                        outliers.add(valid_indices_map[local_idx])
        except:
            pass

        return list(outliers)

    def _calculate_dynamic_thresholds_kmeans(self, p_occupied_all):
        probs = p_occupied_all.cpu().numpy().reshape(-1, 1)
        try:
            kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
            kmeans.fit(probs)
            centers = sorted(kmeans.cluster_centers_.flatten())
        except:
            return 0.1, 0.9

        center_empty, center_occupied = centers[0], centers[1]
        gap = center_occupied - center_empty
        if gap < 0.2:
            return center_empty + 0.1, center_occupied + 0.1
        
        return center_empty + (gap * 0.15), center_occupied - (gap * 0.15)

    def predict_image(self, img_np, occ_temp=3.0, cls_temp=7.0):
        """
        Main logic adapted for numpy input and returning list of labels
        """
        # img_np is RGB (from the API requirements), convert to BGR for cv2
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        try:
            grid_points = find_grid_intersections(img_bgr)
        except Exception:
            # If grid detection fails, return OOD for all squares
            return [13] * 64

        occ_batch = []
        cls_batch = []

        for i in range(64):
            row, col = divmod(i, 8)
            sq_bgra = extract_square_4ch(img_bgr, grid_points, row, col, square_size=64, expansion_factor=1.5)
            occ_batch.append(self.occ_transform(cv2.cvtColor(sq_bgra, cv2.COLOR_BGRA2RGBA)))
            sq_bgr_cls = extract_square_rgb(img_bgr, grid_points, row, col, square_size=64, expansion_factor=0.8)
            cls_batch.append(self.cls_transform(cv2.cvtColor(sq_bgr_cls, cv2.COLOR_BGR2RGB)))

        occ_input = torch.stack(occ_batch).to(self.device)
        cls_input = torch.stack(cls_batch).to(self.device)

        with torch.no_grad():
            occ_logits = self.occ_model(occ_input) / occ_temp
            p_occupied_all = torch.softmax(occ_logits, 1)[:, 1]

            cls_logits = self.cls_model(cls_input) / cls_temp
            cls_probs = torch.softmax(cls_logits, 1)
            cls_max_probs, cls_preds = torch.max(cls_probs, 1)

        # Dynamic Thresholds
        t_low, t_high = self._calculate_dynamic_thresholds_kmeans(p_occupied_all)
        
        # Classifier Confidence Check
        sure_indices = (p_occupied_all > t_high).nonzero(as_tuple=True)[0]
        if len(sure_indices) > 0:
            avg_cls_confidence = torch.mean(cls_max_probs[sure_indices]).item()
            cls_dynamic_thresh = avg_cls_confidence * 0.85
        else:
            cls_dynamic_thresh = 0.5

        thresh_reject = cls_dynamic_thresh * 0.90
        thresh_rescue = cls_dynamic_thresh * 1.1

        # Decision Logic
        final_ids = []
        low_conf_indices = []
        temp_decisions = {}

        for i in range(64):
            p_occ = p_occupied_all[i].item()
            p_cls = cls_max_probs[i].item()
            pred_idx = cls_preds[i].item()
            best_name = self.class_names[pred_idx]

            if p_occ < t_low:
                low_conf_indices.append(i)
                temp_decisions[i] = 'Pending'
            elif p_occ > t_high:
                if p_cls > thresh_reject:
                    temp_decisions[i] = best_name # Occupied
                else:
                    temp_decisions[i] = 'OOD' # Rejected by classifier
            else:
                # Gray zone
                if p_cls > thresh_rescue:
                    temp_decisions[i] = best_name # Rescued
                else:
                    temp_decisions[i] = 'OOD'

        # Visual Outlier Analysis for empty candidates
        visual_outliers = self._analyze_visual_outliers(img_bgr, grid_points, low_conf_indices)
        for idx in low_conf_indices:
            if idx in visual_outliers:
                temp_decisions[idx] = 'OOD'
            else:
                temp_decisions[idx] = 'Empty'

        # Convert names to IDs
        for i in range(64):
            decision = temp_decisions[i]
            # If the prediction is a piece name, map it. Otherwise map 'Empty'/'OOD'
            # If standard key not found (e.g. OOD), default to 13
            final_id = self.name_to_id.get(decision, 13) 
            final_ids.append(final_id)

        return final_ids

# ==========================================
# 4. Global Setup & API Function
# ==========================================

# Ensure models are in a 'models' folder relative to this file
try:
    _CHESS_SYSTEM = ChessSystem(
        occ_path='./models/occ_model.pth',
        cls_path='./models/piece_model.pth'
    )
except Exception as e:
    print(f"Warning: Failed to load models. Make sure 'models/' folder exists. Error: {e}")
    _CHESS_SYSTEM = None

def predict_board(image: np.ndarray) -> torch.Tensor:
    """
    Required API function for evaluation.
    Input: RGB image (H, W, 3) uint8
    Output: 8x8 torch.Tensor (int64) on CPU
    """
    if _CHESS_SYSTEM is None:
        # Fallback if initialization failed (should return OODs)
        return torch.full((8, 8), 13, dtype=torch.int64).cpu()

    # Run inference
    # Note: image is already RGB numpy array as per requirements
    flat_results = _CHESS_SYSTEM.predict_image(image)
    
    # Reshape 64 -> 8x8
    board_matrix = np.array(flat_results, dtype=np.int64).reshape(8, 8)
    
    # Return as torch Tensor on CPU
    return torch.from_numpy(board_matrix).cpu()