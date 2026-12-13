"""
Feature extraction and matching algorithms.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Union


class FeatureExtractor:
    """Advanced feature extraction with multiple algorithms."""
    
    def __init__(self, algorithm='SIFT', nfeatures=1000, **kwargs):
        """
        Initialize feature extractor.
        
        Args:
            algorithm: Feature detection algorithm ('SIFT', 'ORB', 'AKAZE')
            nfeatures: Maximum number of features to extract
            **kwargs: Additional algorithm-specific parameters
        """
        self.algorithm = algorithm
        self.nfeatures = nfeatures
        
        if algorithm == 'SIFT':
            self.detector = cv2.SIFT_create(nfeatures=nfeatures)
        elif algorithm == 'ORB':
            self.detector = cv2.ORB_create(nfeatures=nfeatures)
        elif algorithm == 'AKAZE':
            self.detector = cv2.AKAZE_create()
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    def extract_features(self, image: np.ndarray, 
                         mask: Optional[np.ndarray] = None) -> Tuple[List, np.ndarray]:
        """Extract features from a single image, optionally using a mask."""
        return self.detector.detectAndCompute(image, mask=mask)
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Enhance image for better feature detection."""
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        
        # Optional: Apply mild Gaussian blur to reduce noise
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0.5)
        
        return enhanced
    
    def extract_multiscale_features(self, image: np.ndarray, scales: List[float] = None) -> Tuple[List, np.ndarray]:
        """
        Extract features at multiple scales for better robustness.
        
        Args:
            image: Input image
            scales: List of scale factors (default: [0.8, 1.0, 1.2])
            
        Returns:
            Combined keypoints and descriptors from all scales
        """
        if scales is None:
            scales = [0.8, 1.0, 1.2]
        
        all_keypoints = []
        all_descriptors = []
        
        for scale in scales:
            if scale != 1.0:
                h, w = image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                scaled_img = cv2.resize(image, (new_w, new_h))
            else:
                scaled_img = image
            
            kp, desc = self.extract_features(scaled_img)
            
            if kp and desc is not None:
                # Adjust keypoint coordinates back to original scale
                if scale != 1.0:
                    for keypoint in kp:
                        keypoint.pt = (keypoint.pt[0] / scale, keypoint.pt[1] / scale)
                
                all_keypoints.extend(kp)
                if len(all_descriptors) == 0:
                    all_descriptors = desc
                else:
                    all_descriptors = np.vstack([all_descriptors, desc])
        
        return all_keypoints, all_descriptors


class FeatureMatcher:
    """Advanced feature matching with multiple algorithms and filtering."""
    
    def __init__(self, matcher_type='BF', distance_threshold=0.75, cross_check=True):
        """
        Initialize feature matcher.
        
        Args:
            matcher_type: Matching algorithm ('BF', 'FLANN')
            distance_threshold: Ratio test threshold for good matches
            cross_check: Whether to use cross-checking
        """
        self.matcher_type = matcher_type
        self.distance_threshold = distance_threshold
        self.cross_check = cross_check
        
        if matcher_type == 'BF':
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=cross_check)
        elif matcher_type == 'FLANN':
            # FLANN parameters for SIFT/SURF
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            raise ValueError(f"Unsupported matcher type: {matcher_type}")
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """
        Match features between two descriptor sets.
        
        Args:
            desc1: First set of descriptors
            desc2: Second set of descriptors
            
        Returns:
            List of good matches
        """
        if desc1 is None or desc2 is None:
            return []
        
        if self.matcher_type == 'BF' and self.cross_check:
            matches = self.matcher.match(desc1, desc2)
            matches = sorted(matches, key=lambda x: x.distance)
        else:
            # Use ratio test for better matching
            raw_matches = self.matcher.knnMatch(desc1, desc2, k=2)
            matches = self._apply_ratio_test(raw_matches)
        
        return matches
    
    def _apply_ratio_test(self, raw_matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
        """Apply Lowe's ratio test to filter good matches."""
        good_matches = []
        
        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                # Apply ratio test
                if m.distance < self.distance_threshold * n.distance:
                    good_matches.append(m)
        
        return good_matches
    
    def match_with_geometric_verification(self, kp1: List, desc1: np.ndarray, 
                                        kp2: List, desc2: np.ndarray,
                                        K: np.ndarray) -> Tuple[List[cv2.DMatch], np.ndarray]:
        """
        Match features with geometric verification using fundamental matrix.
        
        Args:
            kp1, kp2: Keypoints from both images
            desc1, desc2: Descriptors from both images  
            K: Camera intrinsic matrix
            
        Returns:
            Tuple of (verified_matches, inlier_mask)
        """
        initial_matches = self.match_features(desc1, desc2)
        
        if len(initial_matches) < 8:
            return [], np.array([])
        
        # Extract point coordinates
        pts1 = np.float32([kp1[m.queryIdx].pt for m in initial_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in initial_matches])
        
        # Compute fundamental matrix with RANSAC
        F, mask = cv2.findFundamentalMat(pts1, pts2, 
                                        cv2.FM_RANSAC, 
                                        ransacReprojThreshold=1.0,
                                        confidence=0.99)
        
        if mask is None:
            return [], np.array([])
        
        # Filter matches using inlier mask
        verified_matches = [initial_matches[i] for i in range(len(initial_matches)) if mask[i]]
        
        return verified_matches, mask.flatten()
    
    def match_multiple_images(self, descriptors_list: List[np.ndarray]) -> List[List[cv2.DMatch]]:
        """
        Match features across multiple images.
        
        Args:
            descriptors_list: List of descriptor arrays for each image
            
        Returns:
            List of match lists for each consecutive image pair
        """
        all_matches = []
        
        for i in range(len(descriptors_list) - 1):
            matches = self.match_features(descriptors_list[i], descriptors_list[i + 1])
            all_matches.append(matches)
        
        return all_matches