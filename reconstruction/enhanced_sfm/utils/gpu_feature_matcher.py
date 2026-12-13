"""
PyTorch CUDA 기반 Feature Detection & Matching
OpenCV CUDA 대신 PyTorch를 사용한 GPU 가속화
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import kornia as K
import kornia.feature as KF
from typing import Tuple, List, Dict
import time

class GPUFeatureMatcher:
    """PyTorch CUDA 기반 Feature Detection & Matching"""
    
    def __init__(self, max_features: int = 16384, device: str = 'auto'):
        self.max_features = max_features
        self.device = self._setup_device(device)
        
        # PyTorch CUDA 기반 feature detector 초기화
        self.sift = self._setup_sift_detector()
        print(f"🚀 GPU Feature Matcher initialized on {self.device}")
    
    def _setup_device(self, device: str) -> torch.device:
        """CUDA 디바이스 설정"""
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            else:
                device = 'cpu'
                print("⚠️  CUDA not available, using CPU")
        
        return torch.device(device)
    
    def _setup_sift_detector(self):
        """Kornia SIFT detector 설정"""
        if self.device.type == 'cuda':
            # GPU에서 Kornia SIFT 사용 (간단한 파라미터만)
            try:
                detector = KF.SIFTFeature(
                    num_features=self.max_features,
                    upright=False
                ).to(self.device)
            except Exception as e:
                print(f"⚠️  Kornia SIFT initialization error: {e}")
                print(f"🔄 Trying simplified SIFT configuration...")
                try:
                    detector = KF.SIFTFeature().to(self.device)
                except Exception as e2:
                    print(f"❌ Kornia SIFT failed completely: {e2}")
                    print(f"🔄 Falling back to CPU OpenCV SIFT")
                    detector = cv2.SIFT_create(nfeatures=self.max_features)
                    self.device = torch.device('cpu')
        else:
            # CPU에서는 OpenCV SIFT 사용
            detector = cv2.SIFT_create(nfeatures=self.max_features)
        
        return detector
    
    def extract_features_gpu(self, image_path: str) -> Dict:
        """GPU에서 features 추출"""
        # 이미지 로드
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        if self.device.type == 'cuda':
            return self._extract_features_cuda(image)
        else:
            return self._extract_features_cpu(image)
    
    def _extract_features_cuda(self, image: np.ndarray) -> Dict:
        """CUDA에서 features 추출"""
        start_time = time.time()
        
        # NumPy -> PyTorch tensor
        image_tensor = torch.from_numpy(image).float().to(self.device)
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0) / 255.0  # [1, 1, H, W]
        
        # SIFT features 추출
        with torch.no_grad():
            lafs, descriptors = self.sift(image_tensor)
        
        # Tensor -> NumPy (CPU로 이동)
        keypoints_np = lafs[0].cpu().numpy()  # [N, 2, 3]
        descriptors_np = descriptors[0].cpu().numpy()  # [N, 128]
        
        # OpenCV 형식으로 변환
        keypoints = []
        for i in range(keypoints_np.shape[0]):
            x = keypoints_np[i, 0, 2]
            y = keypoints_np[i, 1, 2]
            scale = keypoints_np[i, 0, 0]
            kp = cv2.KeyPoint(x, y, scale)
            keypoints.append(kp)
        
        extract_time = time.time() - start_time
        print(f"🎮 GPU SIFT: {len(keypoints)} features in {extract_time:.3f}s")
        
        return {
            'keypoints': keypoints,
            'descriptors': descriptors_np,
            'extraction_time': extract_time
        }
    
    def _extract_features_cpu(self, image: np.ndarray) -> Dict:
        """CPU에서 features 추출 (fallback)"""
        start_time = time.time()
        
        keypoints, descriptors = self.sift.detectAndCompute(image, None)
        
        extract_time = time.time() - start_time
        print(f"💻 CPU SIFT: {len(keypoints)} features in {extract_time:.3f}s")
        
        return {
            'keypoints': keypoints,
            'descriptors': descriptors,
            'extraction_time': extract_time
        }
    
    def match_features_gpu(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        """GPU에서 feature matching"""
        if self.device.type == 'cuda':
            return self._match_features_cuda(desc1, desc2)
        else:
            return self._match_features_cpu(desc1, desc2)
    
    def _match_features_cuda(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        """CUDA에서 feature matching"""
        start_time = time.time()
        
        # NumPy -> PyTorch tensor
        desc1_tensor = torch.from_numpy(desc1).to(self.device)
        desc2_tensor = torch.from_numpy(desc2).to(self.device)
        
        # Distance matrix 계산 (GPU)
        with torch.no_grad():
            distances = torch.cdist(desc1_tensor, desc2_tensor, p=2)
        
        # 최근접 이웃 찾기
        min_distances, min_indices = torch.min(distances, dim=1)
        
        # Lowe's ratio test
        distances_sorted, indices_sorted = torch.sort(distances, dim=1)
        ratios = distances_sorted[:, 0] / distances_sorted[:, 1]
        good_matches_mask = ratios < 0.75
        
        # 좋은 매치들만 선별
        good_indices = torch.where(good_matches_mask)[0]
        matches = []
        
        for i in good_indices:
            match = cv2.DMatch(
                queryIdx=i.item(),
                trainIdx=min_indices[i].item(),
                distance=min_distances[i].item()
            )
            matches.append(match)
        
        match_time = time.time() - start_time
        print(f"🎮 GPU Matching: {len(matches)} matches in {match_time:.3f}s")
        
        return matches
    
    def _match_features_cpu(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        """CPU에서 feature matching (fallback)"""
        start_time = time.time()
        
        matcher = cv2.BFMatcher()
        knn_matches = matcher.knnMatch(desc1, desc2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        match_time = time.time() - start_time
        print(f"💻 CPU Matching: {len(good_matches)} matches in {match_time:.3f}s")
        
        return good_matches

def enhance_colmap_with_gpu_features(colmap_integration, image_paths: List[str]):
    """COLMAP pipeline에 GPU feature detection 통합"""
    
    print("\n🚀 Starting GPU-accelerated feature extraction...")
    
    # GPU Feature Matcher 초기화
    gpu_matcher = GPUFeatureMatcher(max_features=16384)
    
    # 각 이미지에서 features 추출
    all_features = {}
    total_start = time.time()
    
    for image_path in image_paths:
        image_name = Path(image_path).name
        print(f"Processing {image_name}...")
        
        try:
            features = gpu_matcher.extract_features_gpu(image_path)
            all_features[image_name] = features
            
        except Exception as e:
            print(f"❌ Error processing {image_name}: {e}")
            continue
    
    total_time = time.time() - total_start
    print(f"\n✅ GPU feature extraction completed in {total_time:.2f}s")
    print(f"📊 Processed {len(all_features)} images")
    
    return all_features, gpu_matcher

if __name__ == "__main__":
    # 테스트
    print("🧪 Testing GPU Feature Matcher...")
    
    # 테스트용 이미지 생성
    test_image = np.random.randint(0, 255, (600, 800), dtype=np.uint8)
    cv2.imwrite("/tmp/test_image.jpg", test_image)
    
    # GPU Feature Matcher 테스트
    matcher = GPUFeatureMatcher()
    features = matcher.extract_features_gpu("/tmp/test_image.jpg")
    
    print(f"✅ Test completed: {len(features['keypoints'])} features extracted")