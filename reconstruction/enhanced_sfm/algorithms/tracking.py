"""
Feature tracking algorithms for multi-view SfM.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple
import networkx as nx


class FeatureTracker:
    """Advanced feature tracking across multiple views."""
    
    def __init__(self, max_track_length: int = 50, min_track_length: int = 2):
        """
        Initialize feature tracker.
        
        Args:
            max_track_length: Maximum length of feature tracks
            min_track_length: Minimum length to keep a track
        """
        self.max_track_length = max_track_length
        self.min_track_length = min_track_length
        self.tracks = {}  # track_id -> list of (image_idx, keypoint_idx)
        self.next_track_id = 0
        
    def build_tracks(self, all_matches: List[List[cv2.DMatch]], 
                    all_keypoints: List[List]) -> Dict[int, List[Tuple[int, int]]]:
        """
        Build feature tracks from consecutive image matches.
        
        Args:
            all_matches: List of matches between consecutive image pairs
            all_keypoints: List of keypoints for each image
            
        Returns:
            Dictionary mapping track_id to list of (image_idx, keypoint_idx)
        """
        # Build a graph where nodes are (image_idx, keypoint_idx) 
        # and edges represent feature matches
        graph = self._build_match_graph(all_matches)
        
        # Find connected components (tracks)
        tracks = self._extract_tracks_from_graph(graph)
        
        # Filter tracks by length
        valid_tracks = {}
        for track_id, track in tracks.items():
            if len(track) >= self.min_track_length:
                # Sort track by image index
                track.sort(key=lambda x: x[0])
                valid_tracks[track_id] = track
        
        self.tracks = valid_tracks
        return valid_tracks
    
    def _build_match_graph(self, all_matches: List[List[cv2.DMatch]]) -> nx.Graph:
        """Build a graph representation of feature matches."""
        G = nx.Graph()
        
        for img_idx, matches in enumerate(all_matches):
            for match in matches:
                node1 = (img_idx, match.queryIdx)
                node2 = (img_idx + 1, match.trainIdx)
                
                # Add edge with match quality as weight
                G.add_edge(node1, node2, weight=1.0/max(match.distance, 1e-6))
        
        return G
    
    def _extract_tracks_from_graph(self, graph: nx.Graph) -> Dict[int, List[Tuple[int, int]]]:
        """Extract feature tracks as connected components."""
        tracks = {}
        track_id = 0
        
        # Find connected components
        for component in nx.connected_components(graph):
            if len(component) >= self.min_track_length:
                tracks[track_id] = list(component)
                track_id += 1
        
        return tracks
    
    def get_common_tracks(self, img1_idx: int, img2_idx: int) -> List[Tuple[int, int, int]]:
        """
        Get tracks that are visible in both images.
        
        Args:
            img1_idx, img2_idx: Image indices
            
        Returns:
            List of (track_id, kp_idx1, kp_idx2) tuples
        """
        common_tracks = []
        
        for track_id, track in self.tracks.items():
            kp1_idx = None
            kp2_idx = None
            
            for img_idx, kp_idx in track:
                if img_idx == img1_idx:
                    kp1_idx = kp_idx
                elif img_idx == img2_idx:
                    kp2_idx = kp_idx
            
            if kp1_idx is not None and kp2_idx is not None:
                common_tracks.append((track_id, kp1_idx, kp2_idx))
        
        return common_tracks
    
    def get_track_statistics(self) -> Dict[str, float]:
        """Get statistics about the current tracks."""
        if not self.tracks:
            return {
                'num_tracks': 0,
                'avg_track_length': 0.0,
                'max_track_length': 0,
                'min_track_length': 0,
                'total_observations': 0
            }
        
        track_lengths = [len(track) for track in self.tracks.values()]
        total_observations = sum(track_lengths)
        
        return {
            'num_tracks': len(self.tracks),
            'avg_track_length': np.mean(track_lengths),
            'max_track_length': max(track_lengths),
            'min_track_length': min(track_lengths),
            'total_observations': total_observations
        }
    
