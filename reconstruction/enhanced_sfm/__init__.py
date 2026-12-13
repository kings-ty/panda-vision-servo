"""
Enhanced Structure from Motion (SfM) Package

A comprehensive SfM implementation with advanced algorithms
for COLMAP-level reconstruction quality.
"""

__version__ = "1.0.0"
__author__ = "Enhanced SfM Team"

from .core.sfm_processor import EnhancedSfMProcessor
from .core.colmap_integration import ColmapPipelineVer3
from .algorithms.feature_processing import FeatureExtractor, FeatureMatcher
from .algorithms.geometry import GeometryEstimator
from .algorithms.optimization import BundleAdjustment, OutlierRemoval
from .visualization.visualizer import SfMVisualizer

__all__ = [
    'EnhancedSfMProcessor',
    'ColmapPipelineVer3', 
    'FeatureExtractor',
    'FeatureMatcher',
    'GeometryEstimator',
    'BundleAdjustment',
    'OutlierRemoval',
    'SfMVisualizer'
]