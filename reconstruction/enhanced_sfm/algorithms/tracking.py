"""
Feature tracking algorithms for multi-view SfM.
"""

import cv2
import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Set, Optional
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
    
    def build_tracks_incremental(self, matches: List[cv2.DMatch], 
                                current_img_idx: int) -> Dict[int, List[Tuple[int, int]]]:
        """
        Build tracks incrementally as new images are added.
        
        Args:
            matches: Matches between previous and current image
            current_img_idx: Index of current image
            
        Returns:
            Updated tracks dictionary
        """
        if current_img_idx == 0:
            # First image, no tracks yet
            return {}
        
        prev_img_idx = current_img_idx - 1
        
        # Track assignment for current matches
        matched_tracks = set()
        
        for match in matches:
            prev_keypoint = (prev_img_idx, match.queryIdx)
            curr_keypoint = (current_img_idx, match.trainIdx)
            
            # Find if previous keypoint belongs to an existing track
            track_found = False
            for track_id, track in self.tracks.items():
                if prev_keypoint in track:
                    # Extend existing track
                    track.append(curr_keypoint)
                    matched_tracks.add(track_id)
                    track_found = True
                    break
            
            if not track_found:
                # Create new track
                self.tracks[self.next_track_id] = [prev_keypoint, curr_keypoint]
                matched_tracks.add(self.next_track_id)
                self.next_track_id += 1
        
        # Clean up tracks that are too long
        for track_id in list(self.tracks.keys()):
            if len(self.tracks[track_id]) > self.max_track_length:
                # Remove oldest observations
                self.tracks[track_id] = self.tracks[track_id][-self.max_track_length:]
        
        return self.tracks
    
    def get_track_observations(self, track_id: int) -> List[Tuple[int, int]]:
        """Get all observations for a specific track."""
        return self.tracks.get(track_id, [])
    
    def get_tracks_for_image(self, image_idx: int) -> List[Tuple[int, int]]:
        """Get all tracks that have observations in a specific image."""
        tracks_in_image = []
        
        for track_id, track in self.tracks.items():
            for img_idx, kp_idx in track:
                if img_idx == image_idx:
                    tracks_in_image.append((track_id, kp_idx))
                    break
        
        return tracks_in_image
    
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
    
    def filter_tracks_by_length(self, min_length: int = 3) -> Dict[int, List[Tuple[int, int]]]:
        """Filter tracks by minimum length."""
        filtered_tracks = {}
        
        for track_id, track in self.tracks.items():
            if len(track) >= min_length:
                filtered_tracks[track_id] = track
        
        return filtered_tracks
    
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
    
    def merge_similar_tracks(self, distance_threshold: float = 2.0) -> Dict[int, List[Tuple[int, int]]]:
        """
        Merge tracks that represent the same 3D point.
        
        Args:
            distance_threshold: Maximum pixel distance to merge tracks
            
        Returns:
            Merged tracks dictionary
        """
        # This is a simplified version - in practice, you'd use 3D positions
        # or more sophisticated similarity measures
        
        tracks_to_merge = []
        
        # Find pairs of tracks that might represent the same feature
        track_ids = list(self.tracks.keys())
        for i in range(len(track_ids)):
            for j in range(i + 1, len(track_ids)):
                track1_id, track2_id = track_ids[i], track_ids[j]
                track1, track2 = self.tracks[track1_id], self.tracks[track2_id]
                
                # Check for common images
                common_images = self._get_common_images(track1, track2)
                if len(common_images) > 0:
                    # If tracks have observations in same images, they're different features
                    continue
                
                # Check if tracks could be merged based on temporal continuity
                if self._can_merge_tracks(track1, track2):
                    tracks_to_merge.append((track1_id, track2_id))
        
        # Merge tracks
        merged_tracks = dict(self.tracks)
        for track1_id, track2_id in tracks_to_merge:
            if track1_id in merged_tracks and track2_id in merged_tracks:
                # Merge track2 into track1
                merged_tracks[track1_id].extend(merged_tracks[track2_id])
                del merged_tracks[track2_id]
        
        self.tracks = merged_tracks
        return merged_tracks
    
    def _get_common_images(self, track1: List[Tuple[int, int]], 
                          track2: List[Tuple[int, int]]) -> Set[int]:
        """Get images that have observations in both tracks."""
        images1 = {img_idx for img_idx, _ in track1}
        images2 = {img_idx for img_idx, _ in track2}
        return images1.intersection(images2)
    
    def _can_merge_tracks(self, track1: List[Tuple[int, int]], 
                         track2: List[Tuple[int, int]]) -> bool:
        """Check if two tracks can be merged based on temporal continuity."""
        # Get image ranges for both tracks
        images1 = [img_idx for img_idx, _ in track1]
        images2 = [img_idx for img_idx, _ in track2]
        
        min1, max1 = min(images1), max(images1)
        min2, max2 = min(images2), max(images2)
        
        # Tracks can be merged if they don't overlap and are consecutive
        if max1 + 1 == min2 or max2 + 1 == min1:
            return True
        
        return False
    
    def visualize_tracks(self, images: List[np.ndarray], 
                        all_keypoints: List[List],
                        max_tracks_to_show: int = 50) -> List[np.ndarray]:
        """
        Create visualization of feature tracks across images.
        
        Args:
            images: List of images
            all_keypoints: List of keypoints for each image
            max_tracks_to_show: Maximum number of tracks to visualize
            
        Returns:
            List of images with tracks drawn
        """
        visualized_images = [img.copy() for img in images]
        
        # Select tracks to visualize
        track_ids = list(self.tracks.keys())[:max_tracks_to_show]
        
        # Generate random colors for tracks
        colors = [(np.random.randint(0, 255), np.random.randint(0, 255), 
                  np.random.randint(0, 255)) for _ in track_ids]
        
        for i, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            color = colors[i]
            
            # Draw track points and connections
            prev_point = None
            for img_idx, kp_idx in sorted(track):
                if img_idx < len(all_keypoints) and kp_idx < len(all_keypoints[img_idx]):
                    keypoint = all_keypoints[img_idx][kp_idx]
                    point = tuple(map(int, keypoint.pt))
                    
                    # Draw keypoint
                    cv2.circle(visualized_images[img_idx], point, 3, color, -1)
                    
                    # Draw connection to previous point (if in consecutive images)
                    if prev_point is not None and img_idx > 0:
                        prev_img_idx = img_idx - 1
                        if prev_img_idx < len(visualized_images):
                            cv2.line(visualized_images[prev_img_idx], prev_point, point, color, 1)
                    
                    prev_point = point
        
        return visualized_images