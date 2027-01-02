"""
Specialized plot generators for different aspects of SfM reconstruction.
"""
import numpy as np
from typing import List
import cv2


class PlotGenerator:
    """Generate specialized plots for SfM analysis."""
    
    @staticmethod
    def create_feature_matches_plot(img1: np.ndarray, img2: np.ndarray,
                                  kp1: List, kp2: List, 
                                  matches: List[cv2.DMatch],
                                  max_matches: int = 50) -> np.ndarray:
        """
        Create feature matching visualization.
        
        Args:
            img1, img2: Input images
            kp1, kp2: Keypoints
            matches: Feature matches
            max_matches: Maximum number of matches to display
            
        Returns:
            Combined image with matches drawn
        """
        # Limit number of matches for clarity
        display_matches = matches[:max_matches] if len(matches) > max_matches else matches
        
        # Create match visualization
        match_img = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        return match_img
    
