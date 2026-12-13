"""
Simple GPU Feature Detection using PyTorch & Kornia
Implements full GPU-accelerated Feature Detection using Kornia
"""

import torch
import cv2
import numpy as np
from typing import Dict, List, Tuple
import time

# Try importing Kornia
try:
    import kornia as K
    import kornia.feature as KF
    KORNIA_AVAILABLE = True
except ImportError:
    KORNIA_AVAILABLE = False
    print("⚠️ Kornia not found. Falling back to OpenCV SIFT.")

class SimpleGPUFeatureDetector:
    """
    PyTorch & Kornia based GPU Feature Detection
    Uses Kornia for GPU SIFT extraction and matching if available (very fast)
    Otherwise uses OpenCV SIFT (CPU) + PyTorch Matching (GPU)
    """
    
    def __init__(self, max_features: int = 16384, device: str = 'cuda', 
                 contrast_threshold: float = 0.0133, edge_threshold: int = 10):
        self.max_features = max_features
        self.device = self._setup_device(device)
        self.use_kornia = KORNIA_AVAILABLE and self.device.type == 'cuda'
        
        if self.use_kornia:
            print(f"🚀 Initializing Kornia SIFT (GPU Accelerated)")
            # Initialize Kornia SIFT
            # 8000 features is a good balance for GPU memory
            self.kornia_sift = KF.SIFTFeature(
                num_features=max_features,
                upright=False,  # Rotation invariance
                device=self.device
            )
        else:
            print(f"⚠️ Using Hybrid Mode: OpenCV SIFT (CPU) + PyTorch Matching (GPU)")
            # OpenCV SIFT (Detection on CPU, Matching on GPU)
            self.sift = cv2.SIFT_create(
                nfeatures=max_features,
                contrastThreshold=contrast_threshold,
                edgeThreshold=edge_threshold
            )
        
        print(f"   Device: {self.device}")
        print(f"   Max features: {max_features}")
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup device"""
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            else:
                device = 'cpu'
                print("⚠️  CUDA not available, using CPU")
        
        return torch.device(device)
    
    def extract_features(self, image_path: str, mask: np.ndarray = None) -> Dict:
        """Select Kornia or OpenCV method based on availability"""
        if self.use_kornia:
            return self.extract_features_kornia(image_path, mask)
        else:
            return self.extract_features_simple(image_path, mask)

    def extract_features_kornia(self, image_path: str, mask: np.ndarray = None) -> Dict:
        """Full GPU Feature Extraction using Kornia"""
        start_time = time.time()
        
        # 1. Load image and preprocess (Kornia style)
        # Kornia expects Tensor input (B, C, H, W)
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"Cannot load image: {image_path}")
            
        # Numpy -> Tensor -> GPU
        img_tensor = K.image_to_tensor(img_bgr, False).float() / 255.0
        img_tensor = K.color.bgr_to_grayscale(img_tensor).to(self.device)
        
        # 2. Extract SIFT on GPU
        with torch.no_grad():
            # Kornia SIFTFeature returns: (B, N, 128) descriptors, (B, N, 2) keypoints (xy)
            lafs, responses, descriptors = self.kornia_sift(img_tensor)
            
            # LAFs (Local Affine Frames) to Keypoints (x, y)
            centers = KF.get_laf_center(lafs)
            
        # 3. Organize results (Keep on GPU or convert if needed)
        keypoints_xy = centers[0].cpu().numpy() # (N, 2)
        descriptors_np = descriptors[0].cpu().numpy() # (N, 128)
        descriptors_gpu = descriptors[0]
        
        # Apply Masking
        if mask is not None:
            # mask is (H, W) numpy array, non-zero is valid
            # keypoints_xy are (x, y) coordinates
            valid_indices = []
            h, w = mask.shape
            for i, (x, y) in enumerate(keypoints_xy):
                ix, iy = int(round(x)), int(round(y))
                if 0 <= ix < w and 0 <= iy < h and mask[iy, ix] > 0:
                    valid_indices.append(i)
            
            if len(valid_indices) < len(keypoints_xy):
                valid_indices = np.array(valid_indices)
                keypoints_xy = keypoints_xy[valid_indices]
                descriptors_np = descriptors_np[valid_indices]
                descriptors_gpu = descriptors_gpu[valid_indices] # Tensor slicing
        
        # Create OpenCV KeyPoint object list (for compatibility)
        cv_keypoints = []
        for xy in keypoints_xy:
            cv_keypoints.append(cv2.KeyPoint(x=float(xy[0]), y=float(xy[1]), size=1.0))
            
        extract_time = time.time() - start_time
        print(f"🚀 Kornia SIFT: {len(cv_keypoints)} features in {extract_time:.3f}s")
        
        return {
            'keypoints': cv_keypoints,     # List[cv2.KeyPoint]
            'descriptors': descriptors_np, # (N, 128) numpy array (for compatibility)
            'descriptors_gpu': descriptors_gpu, # (N, 128) torch tensor (for fast matching)
            'extraction_time': extract_time
        }

    def extract_features_simple(self, image_path: str, mask: np.ndarray = None) -> Dict:
        """Legacy method: CPU SIFT + GPU processing"""
        start_time = time.time()
        
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        keypoints, descriptors = self.sift.detectAndCompute(image, mask)
        
        if descriptors is None:
            return {
                'keypoints': [],
                'descriptors': np.array([]).reshape(0, 128),
                'extraction_time': time.time() - start_time
            }
        
        # Move to GPU (for matching)
        descriptors_gpu = None
        if self.device.type == 'cuda':
            descriptors_tensor = torch.from_numpy(descriptors).float().to(self.device)
            descriptors_tensor = torch.nn.functional.normalize(descriptors_tensor, p=2, dim=1)
            descriptors = descriptors_tensor.cpu().numpy() # Normalized back to CPU
            descriptors_gpu = descriptors_tensor
        
        extract_time = time.time() - start_time
        print(f"🐢 OpenCV SIFT: {len(keypoints)} features in {extract_time:.3f}s")
        
        return {
            'keypoints': keypoints,
            'descriptors': descriptors,
            'descriptors_gpu': descriptors_gpu,
            'extraction_time': extract_time
        }
    
    def match_features_gpu(self, desc1_data, desc2_data, kp1: List = None, kp2: List = None) -> List:
        """Feature matching on GPU"""
        self.keypoints1 = kp1
        self.keypoints2 = kp2
        
        # Handle both dictionary input (from extract_features) or direct arrays
        desc1_tensor = None
        desc2_tensor = None
        
        # Check if inputs are dictionaries with pre-loaded GPU tensors
        if isinstance(desc1_data, dict) and 'descriptors_gpu' in desc1_data:
            desc1_tensor = desc1_data['descriptors_gpu']
        elif isinstance(desc1_data, np.ndarray):
            if self.device.type == 'cuda':
                desc1_tensor = torch.from_numpy(desc1_data).float().to(self.device)
        
        if isinstance(desc2_data, dict) and 'descriptors_gpu' in desc2_data:
            desc2_tensor = desc2_data['descriptors_gpu']
        elif isinstance(desc2_data, np.ndarray):
            if self.device.type == 'cuda':
                desc2_tensor = torch.from_numpy(desc2_data).float().to(self.device)

        if self.device.type == 'cuda' and desc1_tensor is not None and desc2_tensor is not None:
            return self._match_features_cuda_tensor(desc1_tensor, desc2_tensor)
        else:
            # Fallback to CPU if tensors not available or not on CUDA
            d1 = desc1_data['descriptors'] if isinstance(desc1_data, dict) else desc1_data
            d2 = desc2_data['descriptors'] if isinstance(desc2_data, dict) else desc2_data
            return self._match_features_cpu(d1, d2)
    
    def _match_features_cuda_tensor(self, desc1_tensor: torch.Tensor, desc2_tensor: torch.Tensor) -> List:
        """GPU Matching accepting Tensor inputs"""
        start_time = time.time()
        try:
            # Ensure normalized
            if not self.use_kornia: # Kornia SIFT descriptors are usually already normalized or we should check
                 desc1_tensor = torch.nn.functional.normalize(desc1_tensor, p=2, dim=1)
                 desc2_tensor = torch.nn.functional.normalize(desc2_tensor, p=2, dim=1)

            # Cosine similarity
            similarities = torch.mm(desc1_tensor, desc2_tensor.t())
            distances = 1.0 - similarities
            
            # Top 2 matches
            sorted_distances, sorted_indices = torch.sort(distances, dim=1)
            
            # Lowe's ratio test
            ratios = sorted_distances[:, 0] / (sorted_distances[:, 1] + 1e-6)
            good_matches_mask = ratios < 0.75 # Standard threshold
            
            good_indices = torch.where(good_matches_mask)[0]
            matches = []
            
            # Bring results to CPU (for match list creation)
            good_indices_cpu = good_indices.cpu().numpy()
            sorted_indices_cpu = sorted_indices.cpu().numpy()
            sorted_distances_cpu = sorted_distances.cpu().numpy()
            
            for i in good_indices_cpu:
                match = cv2.DMatch(
                    _queryIdx=int(i),
                    _trainIdx=int(sorted_indices_cpu[i, 0]), 
                    _distance=float(sorted_distances_cpu[i, 0])
                )
                matches.append(match)
            
            match_time = time.time() - start_time
            print(f"🎮 GPU Matching: {len(matches)} matches in {match_time:.3f}s")
            
            if len(matches) > 8:
                matches = self._apply_ransac(None, None, matches, self.keypoints1, self.keypoints2)
                
            return matches
            
        except Exception as e:
            print(f"⚠️ GPU matching failed: {e}")
            return []

    def _apply_ransac(self, desc1, desc2, matches, kp1, kp2) -> List:
        """Apply RANSAC geometric verification"""
        if len(matches) < 8:
            return matches
            
        try:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            
            # Use USAC_MAGSAC if available (OpenCV 4.5+), otherwise FM_RANSAC
            method = cv2.USAC_MAGSAC if hasattr(cv2, 'USAC_MAGSAC') else cv2.FM_RANSAC
            
            # Stricter threshold (1.0 pixel) for high quality
            # Confidence 0.9999 for robustness
            _, mask = cv2.findFundamentalMat(src_pts, dst_pts, method, 1.0, 0.9999)
            
            if mask is not None:
                mask = mask.ravel().tolist()
                good_matches = [m for i, m in enumerate(matches) if mask[i]]
                
                # Ratio of kept matches
                ratio = len(good_matches) / len(matches)
                print(f"   ✨ RANSAC: {len(matches)} -> {len(good_matches)} matches ({ratio:.1%})")
                
                return good_matches
            
        except Exception as e:
            print(f"   ⚠️ RANSAC failed: {e}")
            
        return matches
    
    def _match_features_cpu(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        """CPU feature matching (fallback)"""
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return []
        
        try:
            matcher = cv2.BFMatcher()
            knn_matches = matcher.knnMatch(desc1, desc2, k=2)
            
            good_matches = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
            
            return good_matches
        except Exception as e:
            print(f"❌ CPU matching failed: {e}")
            return []

def enhance_sfm_with_simple_gpu_features(image_paths: List[str], max_features: int = 16384):
    """
    Execute Kornia GPU Feature Detection
    """
    print(f"\n🚀 Kornia/GPU Feature Detection Starting...")
    print(f"📷 Processing {len(image_paths)} images")
    
    detector = SimpleGPUFeatureDetector(max_features=max_features)
    
    all_features = {}
    total_features = 0
    total_start = time.time()
    
    for i, image_path in enumerate(image_paths):
        image_name = image_path if isinstance(image_path, str) else str(image_path)
        print(f"Processing {i+1}/{len(image_paths)}: {image_name}")
        
        try:
            # extract_features now automatically selects Kornia/OpenCV
            features = detector.extract_features(image_path)
            all_features[image_name] = features
            total_features += len(features['keypoints'])
            
        except Exception as e:
            print(f"❌ Error processing {image_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    total_time = time.time() - total_start
    
    print(f"\n✅ Feature Detection completed:")
    print(f"   📷 Images processed: {len(all_features)}")
    print(f"   🎯 Total features: {total_features:,}")
    print(f"   ⏱️  Total time: {total_time:.2f}s")
    if len(image_paths) > 0:
        print(f"   📈 Avg time per image: {total_time/len(image_paths):.3f}s")
    
    return all_features, detector

if __name__ == "__main__":
    print("🧪 Testing Kornia GPU Feature Detector...")
    
    import tempfile
    import os
    
    # Create dummy image
    test_image = np.random.randint(0, 255, (600, 800), dtype=np.uint8)
    # Make it look a bit like an image with corners for SIFT
    cv2.rectangle(test_image, (50, 50), (200, 200), 255, -1)
    cv2.circle(test_image, (300, 300), 50, 128, -1)
    
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        cv2.imwrite(f.name, test_image)
        test_paths = [f.name]
    
    try:
        features, detector = enhance_sfm_with_simple_gpu_features(test_paths)
        print(f"✅ Test completed: {len(features)} images processed")
    finally:
        for path in test_paths:
            if os.path.exists(path):
                os.unlink(path)