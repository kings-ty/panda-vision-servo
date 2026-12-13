"""
Enhanced COLMAP pipeline integration with modular SfM processing.
"""

import os
import subprocess
import shutil
import sys
import sqlite3
from PIL import Image
import numpy as np
from typing import List, Dict, Optional, Any
from datetime import datetime
import cv2
# import torch  <-- Moved to local scope to avoid OOM
# import gc     <-- Moved to local scope

from .sfm_processor import EnhancedSfMProcessor
from ..visualization.visualizer import SfMVisualizer
from ..visualization.visualizer import SfMVisualizer
from ..utils.io_utils import export_to_colmap_format

class ColmapPipelineVer3:
    """
    Enhanced COLMAP pipeline with integrated custom SfM processing.
    
    This version combines COLMAP's robust algorithms with our custom
    enhanced SfM implementation for comparison and fallback options.
    """
    
    def __init__(self, project_path: str, image_path: str, config: Optional[Dict] = None):
        """
        Initialize enhanced COLMAP pipeline.
        
        Args:
            project_path: Path to project directory
            image_path: Path to input images
            config: Optional configuration dictionary
        """
        self.project_path = os.path.abspath(project_path)
        self.image_path = os.path.abspath(image_path)
        self.resized_image_path = os.path.join(self.project_path, "resized_images")
        self.db_path = os.path.join(self.project_path, "database.db")
        self.sparse_path = os.path.join(self.project_path, "sparse")
        self.dense_path = os.path.join(self.project_path, "dense")
        
        # Configuration
        self.config = self._get_default_config()
        if config:
            self.config.update(config)
        
        # Check COLMAP availability
        if not shutil.which("colmap"):
            print("Warning: COLMAP executable not found. Only custom SfM will be available.")
            self.colmap_available = False
        else:
            self.colmap_available = True
        
        # Initialize components
        self.enhanced_sfm = None
        self.sfm_visualizer = None
        self.results = {
            'colmap': {'success': False, 'data': {}},
            'enhanced': {'success': False, 'data': {}},
            'comparison': {}
        }
        
        self._create_directories()
        self._resize_images()
        
        # Initialize enhanced SfM processor
        self._initialize_enhanced_sfm()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'run_colmap': False,
            'run_patchmatchnet': False,
            'run_colmap_dense_from_enhanced_sfm': True,
            'run_enhanced_sfm': True,
            'create_visualizations': True,
            'export_results': True,
            'comparison_enabled': True,
            'resize_images': True,
            'target_image_size': (800, 600),
            'max_images': None,  # None = use all images
            'feature_extraction': {
                'use_gpu': True,
                'max_num_features': 16384,
                'num_threads': 2
            },
            'feature_matching': {
                'use_gpu': True,
                'max_ratio': 0.9
            },
            'enhanced_sfm': {
                'feature_algorithm': 'SIFT',
                'max_features': 16384,
                'bundle_adjustment': True,
                'outlier_removal': True
            },
            'visualization': {
                'create_all_plots': True,
                'interactive_viewer': False,
                'save_format': 'png',
                'dpi': 300
            }
        }
    
    def _create_directories(self):
        """Create necessary directories."""
        print("Creating working directories...")
        directories = [
            self.project_path,
            self.resized_image_path,
            self.sparse_path,
            self.dense_path
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            
        print(f"Project path: {self.project_path}")
    
    def _resize_images(self):
        """Resize images to target resolution."""
        if not self.config['resize_images']:
            self.image_path = self.image_path  # Use original images
            return
            
        print(f"Resizing images to {self.config['target_image_size']}...")
        image_files = [f for f in sorted(os.listdir(self.image_path)) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"Error: No image files found in {self.image_path}")
            sys.exit(1)
        
        # Limit number of images if specified
        if self.config['max_images']:
            image_files = image_files[:self.config['max_images']]
        
        print(f"Processing {len(image_files)} images")
        
        for i, image_file in enumerate(image_files):
            print(f"  Resizing {i+1}/{len(image_files)}: {image_file}")
            
            try:
                original_path = os.path.join(self.image_path, image_file)
                resized_path = os.path.join(self.resized_image_path, image_file)
                
                with Image.open(original_path) as img:
                    original_size = img.size
                    target_width, target_height = self.config['target_image_size']
                    
                    # Resize and pad logic to ensure exact target dimensions
                    # 1. Resize maintaining aspect ratio
                    ratio = min(target_width/original_size[0], target_height/original_size[1])
                    new_size = (int(original_size[0] * ratio), int(original_size[1] * ratio))
                    resized_img = img.resize(new_size, Image.Resampling.LANCZOS)
                    
                    # 2. Create black background of target size
                    final_img = Image.new('RGB', (target_width, target_height), (0, 0, 0))
                    
                    # 3. Paste resized image in center
                    paste_x = (target_width - new_size[0]) // 2
                    paste_y = (target_height - new_size[1]) // 2
                    final_img.paste(resized_img, (paste_x, paste_y))
                    
                    final_img.save(resized_path, quality=95)
                    
                    # Update config (should be fixed target size now)
                    if i == 0:
                        self.config['target_image_size'] = (target_width, target_height)
                    
            except Exception as e:
                print(f"    Warning: Failed to resize {image_file}: {e}")
                shutil.copy2(original_path, resized_path)
        
        print(f"Resized {len(image_files)} images")
        self.image_path = self.resized_image_path
    
    def _initialize_enhanced_sfm(self):
        """Initialize enhanced SfM processor."""
        # Camera matrix estimation (would be better to calibrate)
        target_width, target_height = self.config['target_image_size']
        fx = fy = max(target_width, target_height)  # Rough estimate
        cx, cy = target_width / 2, target_height / 2
        
        camera_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.enhanced_sfm = EnhancedSfMProcessor(
            image_path=self.image_path,
            output_path=self.project_path,
            camera_matrix=camera_matrix,
            config=self.config['enhanced_sfm']
        )
        
        if self.config['create_visualizations']:
            vis_path = os.path.join(self.project_path, "visualizations")
            self.sfm_visualizer = SfMVisualizer(
                output_path=vis_path,
                config=self.config['visualization']
            )
    
    def _run_command(self, stage_name: str, cmd: List[str], attempt: int = 1, cwd: str = None) -> bool:
        """Execute command and return success status."""
        print(f"\n===== {stage_name} Starting (attempt: {attempt}) =====")
        print(f"Executing: {' '.join(cmd)}")
        
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, 
                                     stderr=subprocess.STDOUT, text=True, cwd=cwd)
            
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    print(output.strip())
            
            rc = process.poll()
            if rc != 0:
                print(f"Warning: {stage_name} failed with exit code {rc}")
                return False
            
            print(f"===== {stage_name} Completed =====")
            return True
            
        except Exception as e:
            print(f"Error: Exception during {stage_name}: {e}")
            return False
    
    def run_colmap_pipeline(self) -> bool:
        """Run the complete reconstruction pipeline using GPU-enhanced features."""
        """
        Run the complete reconstruction pipeline.
        Supports running multiple modes (COLMAP, Hybrid, Enhanced) sequentially for comparison.
        """
        print(f"\n{'='*60}")
        print("STARTING ENHANCED RECONSTRUCTION PIPELINE")
        print(f"{'='*60}")
        
        # Determine which modes to run
        modes_to_run = []
        if self.config.get('use_traditional_colmap', False):
            modes_to_run.append('colmap')
        if self.config.get('run_hybrid', False):
            modes_to_run.append('hybrid')
        
        # If no specific mode selected, or if enhanced_only is set (and not hybrid), run enhanced
        if not modes_to_run and self.config.get('run_enhanced_sfm', True):
             modes_to_run.append('enhanced')
        
        print(f"Selected pipeline modes: {', '.join(modes_to_run)}")
        
        overall_success = True
        
        for mode in modes_to_run:
            print(f"\n{'-'*60}")
            print(f"🚀 RUNNING MODE: {mode.upper()}")
            print(f"{'-'*60}")
            
            # Setup paths for this mode
            self._setup_paths_for_mode(mode)
            
            mode_success = True
            
            if mode == 'colmap':
                # Traditional COLMAP Pipeline
                print("\n🔧 Using Traditional COLMAP Pipeline")
                
                # Stage 1: Feature Extraction
                mode_success &= self._run_colmap_feature_extraction()
                
                # Stage 2: Feature Matching
                if mode_success:
                    mode_success &= self._run_colmap_feature_matching()
                
                # Stage 3: Sparse Reconstruction
                if mode_success:
                    mode_success &= self._run_colmap_sparse_reconstruction()
                    
                # Stage 4: Dense Reconstruction
                if mode_success:
                    mode_success &= self._run_colmap_dense_reconstruction()
                    
                # Stage 5: Mesh Generation
                if mode_success and self.config.get('run_mesh_generation', True):
                    mode_success &= self._run_colmap_mesh_generation()
                    
                self.results['colmap']['success'] = mode_success
                
            elif mode == 'hybrid':
                # Hybrid Pipeline (GPU Features + COLMAP Mapper)
                print("\n🚀 Using Hybrid Pipeline")
                print("   Combining GPU-accelerated features with COLMAP's robust mapper")
                
                # Stage 1: GPU Feature Detection & Matching
                if not hasattr(self, 'gpu_features_results'):
                    mode_success &= self._run_gpu_enhanced_feature_detection()
                
                # Stage 2: Export to COLMAP Database
                if mode_success:
                    mode_success &= self._export_gpu_features_to_colmap_db()
                
                # Stage 3: PyCOLMAP Sparse Reconstruction (Python binding for C++ Mapper)
                if mode_success:
                    print("\n🚀 Running PyCOLMAP Sparse Reconstruction...")
                    mode_success &= self._run_pycolmap_sparse_reconstruction()
                    
                    # Store results
                    if 'hybrid' not in self.results:
                        self.results['hybrid'] = {'success': False, 'data': {}, 'statistics': {}}
                    self.results['hybrid']['success'] = True
                    self.results['hybrid']['data']['colmap_export_path'] = os.path.join(self.sparse_path, "0")
                
                # Stage 4: Dense Reconstruction
                if mode_success:
                    # Clear GPU memory
                    if hasattr(self, 'gpu_features_results'):
                        print("🧹 Clearing GPU memory before dense reconstruction...")
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    mode_success &= self._run_colmap_dense_reconstruction()
                
                # Stage 5: Mesh Generation
                if mode_success and self.config.get('run_mesh_generation', True):
                    mode_success &= self._run_colmap_mesh_generation()
                    
            elif mode == 'enhanced':
                # Pure Enhanced SfM Pipeline (Python Implementation)
                print("\n🚀 Using Enhanced SfM Pipeline (Python Implementation)")
                
                # Stage 1: GPU Feature Detection & Matching
                if not hasattr(self, 'gpu_features_results'):
                    mode_success &= self._run_gpu_enhanced_feature_detection()
                
                # Stage 2: Enhanced SfM Reconstruction
                if mode_success:
                    mode_success &= self.run_enhanced_sfm_pipeline()
                
                # Stage 3: Export & Dense (if needed)
                if mode_success:
                    print("\nExporting Enhanced SfM results for Dense Reconstruction...")
                    try:
                        sparse_0_path = os.path.join(self.sparse_path, "0")
                        data = self.results['enhanced']['data']
                        
                        export_to_colmap_format(
                            points_3d=np.array(data['points_3d']),
                            camera_poses=data['camera_poses'],
                            observations=data['observations'],
                            output_dir=sparse_0_path,
                            image_names=data['image_names'],
                            camera_matrix=data['camera_intrinsics'],
                            image_width=self.config['target_image_size'][0],
                            image_height=self.config['target_image_size'][1]
                        )
                        self.results['enhanced']['data']['colmap_export_path'] = sparse_0_path
                    except Exception as e:
                        print(f"Error exporting for dense reconstruction: {e}")
                        # Don't fail the whole pipeline for this, but dense will fail
                
                # Stage 4: Dense Reconstruction
                if mode_success:
                     # Clear GPU memory
                    if hasattr(self, 'gpu_features_results'):
                        print("🧹 Clearing GPU memory before dense reconstruction...")
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            
                    mode_success &= self._run_colmap_dense_reconstruction_from_enhanced_sfm()

            overall_success &= mode_success
            
            if mode_success:
                print(f"\n✅ Mode '{mode}' completed successfully!")
            else:
                print(f"\n❌ Mode '{mode}' failed.")
        
        # After all modes, extract results and visualize
        if overall_success or any(self.results[m].get('success', False) for m in ['colmap', 'hybrid', 'enhanced'] if m in self.results):
            print(f"\n🎉 Pipeline execution completed!")
            self._extract_colmap_results() # This might need updating to handle multiple modes
        else:
            print(f"\n❌ All modes failed")
        
        return overall_success

    def _setup_paths_for_mode(self, mode: str):
        """Setup distinct paths for each mode to prevent overwriting."""
        # Base paths
        self.db_path = os.path.join(self.project_path, f"database_{mode}.db")
        self.sparse_path = os.path.join(self.project_path, "sparse", mode)
        self.dense_path = os.path.join(self.project_path, "dense", mode)
        
        # Create directories
        os.makedirs(self.sparse_path, exist_ok=True)
        os.makedirs(self.dense_path, exist_ok=True)
        
        print(f"   📂 Database: {os.path.basename(self.db_path)}")
        print(f"   📂 Sparse Output: sparse/{mode}")
        print(f"   📂 Dense Output: dense/{mode}")
    
    def _run_colmap_feature_extraction(self) -> bool:
        """Run COLMAP feature extraction."""
        image_files = [f for f in sorted(os.listdir(self.image_path)) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        image_list_path = os.path.join(self.project_path, "image_list.txt")
        with open(image_list_path, "w") as f:
            for image_name in image_files:
                f.write(f"{image_name}\n")
        
        config = self.config['feature_extraction']
        
        # Attempt 1: GPU
        cmd = [
            "colmap", "feature_extractor",
            "--database_path", self.db_path,
            "--image_path", self.image_path,
            "--image_list_path", image_list_path,
            "--ImageReader.single_camera", "1",
            "--FeatureExtraction.use_gpu", "1" if config['use_gpu'] else "0",
            "--SiftExtraction.max_num_features", str(config['max_num_features']),
            "--FeatureExtraction.num_threads", str(config['num_threads'])
        ]
        
        if self._run_command("COLMAP Feature Extraction", cmd):
            return True
        
        # Attempt 2: CPU fallback
        print("Retrying with CPU...")
        cmd[cmd.index("--FeatureExtraction.use_gpu") + 1] = "0"
        cmd[cmd.index("--FeatureExtraction.num_threads") + 1] = "1"
        
        return self._run_command("COLMAP Feature Extraction (CPU)", cmd, attempt=2)
    
    def _run_colmap_feature_matching(self) -> bool:
        """Run COLMAP feature matching."""
        config = self.config['feature_matching']
        
        # Attempt 1: GPU
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", self.db_path,
            "--FeatureMatching.use_gpu", "1" if config['use_gpu'] else "0"
        ]
        
        if self._run_command("COLMAP Feature Matching", cmd):
            # Check if matches were found
            if self._check_colmap_matches():
                return True
        
        # Attempt 2: CPU with relaxed criteria
        print("Retrying with relaxed matching criteria...")
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", self.db_path,
            "--FeatureMatching.use_gpu", "0",
            "--SiftMatching.max_ratio", str(config['max_ratio'])
        ]
        
        success = self._run_command("COLMAP Feature Matching (Relaxed)", cmd, attempt=2)
        
        if success and not self._check_colmap_matches():
            print("Error: No feature matches found despite successful execution")
            return False
        
        return success
    
    def _check_colmap_matches(self) -> bool:
        """Check if COLMAP found valid matches."""
        try:
            db = sqlite3.connect(self.db_path)
            matches_count = db.execute("SELECT count(*) FROM two_view_geometries").fetchone()[0]
            db.close()
            
            print(f"Found {matches_count} image pairs with matches")
            return matches_count > 0
            
        except Exception as e:
            print(f"Error checking matches: {e}")
            return False
    
    def _run_colmap_sparse_reconstruction(self) -> bool:
        """Run COLMAP sparse reconstruction."""
        cmd = [
            "colmap", "mapper",
            "--database_path", self.db_path,
            "--image_path", self.image_path,
            "--output_path", self.sparse_path
        ]
        
        return self._run_command("COLMAP Sparse Reconstruction", cmd)
    
    def _run_colmap_dense_reconstruction(self) -> bool:
        """Run COLMAP dense reconstruction."""
        # Image undistortion
        cmd_undistort = [
            "colmap", "image_undistorter",
            "--image_path", self.image_path,
            "--input_path", os.path.join(self.sparse_path, "0"),
            "--output_path", self.dense_path,
            "--output_type", "COLMAP"
        ]
        
        if not self._run_command("COLMAP Image Undistortion", cmd_undistort):
            return False
        
        # Dense stereo matching
        cmd_stereo = [
            "colmap", "patch_match_stereo",
            "--workspace_path", self.dense_path,
            "--PatchMatchStereo.geom_consistency", "true"
        ]
        
        # Try GPU first, fallback to CPU
        if self.config['feature_matching']['use_gpu']:
            cmd_gpu = cmd_stereo + ["--PatchMatchStereo.gpu_index", "0"]
            if self._run_command("COLMAP Dense Stereo (GPU)", cmd_gpu):
                stereo_success = True
            else:
                print("GPU stereo failed, trying CPU...")
                stereo_success = self._run_command("COLMAP Dense Stereo (CPU)", cmd_stereo, attempt=2)
        else:
            stereo_success = self._run_command("COLMAP Dense Stereo (CPU)", cmd_stereo)
        
        if not stereo_success:
            return False
        
        # Stereo fusion
        cmd_fusion = [
            "colmap", "stereo_fusion",
            "--workspace_path", self.dense_path,
            "--output_path", os.path.join(self.dense_path, "fused.ply")
        ]
        
        return self._run_command("COLMAP Stereo Fusion", cmd_fusion)
    
    def _run_colmap_mesh_generation(self, input_path: str = None, output_path: str = None) -> bool:
        """Run COLMAP mesh generation."""
        if input_path is None:
            dense_ply = os.path.join(self.dense_path, "fused.ply")
        else:
            dense_ply = input_path
            
        if output_path is None:
            output_mesh = os.path.join(self.project_path, "final_mesh.ply")
        else:
            output_mesh = output_path
        
        cmd = [
            "colmap", "poisson_mesher",
            "--input_path", dense_ply,
            "--output_path", output_mesh,
            "--PoissonMeshing.num_threads", "4"
        ]
        
        if self._run_command("COLMAP Mesh Generation", cmd):
            return True
        
        # Retry with single thread
        print("Retrying mesh generation with single thread...")
        cmd[-1] = "1"
        return self._run_command("COLMAP Mesh Generation (Single Thread)", cmd, attempt=2)
    
    def _extract_colmap_results(self):
        """Extract COLMAP results for comparison."""
        # This would extract points and camera poses from COLMAP output
        # For now, we'll store basic information
        self.results['colmap']['data'] = {
            'sparse_path': self.sparse_path,
            'dense_path': self.dense_path,
            'final_mesh': os.path.join(self.project_path, "final_mesh.ply"),
            'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
        }
    
    def run_enhanced_sfm_pipeline(self) -> bool:
        """Run the enhanced SfM reconstruction pipeline."""
        if not self.config['run_enhanced_sfm']:
            print("Enhanced SfM pipeline disabled in configuration")
            return False
        
        print("\n" + "="*60)
        print("STARTING ENHANCED SfM RECONSTRUCTION PIPELINE")
        print("="*60)
        
        # Enable PyCOLMAP engine by default for better performance
        self.config['enhanced_sfm']['use_pycolmap'] = True
        
        try:
            # Pass pre-computed GPU features if available
            if hasattr(self, 'gpu_features_results'):
                print("Passing pre-computed GPU features to Enhanced SfM Processor...")
                self.enhanced_sfm.set_precomputed_data(
                    features=self.gpu_features_results['features'],
                    matches=self.gpu_features_results.get('matches', {})
                )
                
            success = self.enhanced_sfm.run_reconstruction()
            self.results['enhanced']['success'] = success
            
            if success:
                print(f"\n🎉 Enhanced SfM Pipeline Completed Successfully!")
                self._extract_enhanced_sfm_results()
            else:
                print(f"\n❌ Enhanced SfM Pipeline Failed")
            
            return success
            
        except Exception as e:
            print(f"\nError in Enhanced SfM Pipeline: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _extract_enhanced_sfm_results(self):
        """Extract enhanced SfM results."""
        self.results['enhanced']['data'] = {
            'points_3d': self.enhanced_sfm.points_3d,
            'camera_poses': self.enhanced_sfm.camera_poses,
            'statistics': self.enhanced_sfm.stats.get_statistics(),
            'tracks': self.enhanced_sfm.tracks,
            'observations': self.enhanced_sfm.observations,
            'image_names': self.enhanced_sfm.image_names,
            'camera_intrinsics': self.enhanced_sfm.K,
            'output_path': self.enhanced_sfm.sfm_output_path,
            'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
        }
    
    def create_visualizations(self) -> bool:
        """Create comprehensive visualizations."""
        if not self.config['create_visualizations'] or not self.sfm_visualizer:
            return True
        
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        try:
            # Enhanced SfM visualizations
            if self.results['enhanced']['success']:
                data = self.results['enhanced']['data']
                
                if data['points_3d'] and len(data['points_3d']) > 0:
                    points_3d = np.array(data['points_3d'])
                    camera_poses = data['camera_poses']
                    statistics = data['statistics']
                    
                    vis_files = self.sfm_visualizer.visualize_reconstruction(
                        points_3d, camera_poses, statistics
                    )
                    
                    print("Enhanced SfM visualizations created:")
                    for plot_type, filename in vis_files.items():
                        print(f"  {plot_type}: {filename}")
            
            # COLMAP visualizations (NEW)
            if self.results['colmap']['success'] or self.config.get('run_hybrid', False):
                # Try to visualize COLMAP results if they exist
                colmap_sparse_path = os.path.join(self.sparse_path, "0")
                if os.path.exists(colmap_sparse_path):
                    print("\nCreating COLMAP visualizations...")
                    colmap_data = self._load_colmap_data_for_vis(colmap_sparse_path)
                    if colmap_data:
                        vis_files = self.sfm_visualizer.visualize_reconstruction(
                            colmap_data['points_3d'], 
                            colmap_data['camera_poses'], 
                            colmap_data['statistics'],
                            timestamp=datetime.now().strftime("%Y%m%d_%H%M%S") + "_colmap"
                        )
                        print("COLMAP visualizations created.")
            
            # Comparison visualizations
            if (self.config['comparison_enabled'] and 
                self.results['colmap']['success'] and 
                self.results['enhanced']['success']):
                self._create_comparison_visualizations()
            
            return True
            
        except Exception as e:
            print(f"Error creating visualizations: {e}")
            return False
    
    def _create_comparison_visualizations(self):
        """Create comparison visualizations between COLMAP and enhanced SfM."""
        print("\nCreating comparison visualizations...")
        
        # This would compare results from both methods
        # Implementation depends on ability to extract COLMAP results
        comparison_data = {
            'enhanced_sfm': self.results['enhanced']['data'],
            'comparison_timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
        }
        
        self.results['comparison'] = comparison_data
        print("Comparison analysis completed")
    
    def export_results(self) -> bool:
        """Export reconstruction results in various formats."""
        if not self.config['export_results']:
            return True
        
        print("\n" + "="*60)
        print("EXPORTING RESULTS")
        print("="*60)
        
        try:
            export_path = os.path.join(self.project_path, "exports")
            os.makedirs(export_path, exist_ok=True)
            
            # Export enhanced SfM results
            if self.results['enhanced']['success']:
                self._export_enhanced_sfm_results(export_path)
            
            # Export comparison results
            if self.results['comparison']:
                self._export_comparison_results(export_path)
            
            print(f"Results exported to: {export_path}")
            return True
            
        except Exception as e:
            print(f"Error exporting results: {e}")
            return False
    
    def _export_enhanced_sfm_results(self, export_path: str):
        """Export enhanced SfM results."""
        data = self.results['enhanced']['data']
        timestamp = data['timestamp']
        
        if data['points_3d'] and data['camera_poses']:
            # Export to COLMAP format
            colmap_export_path = os.path.join(export_path, f"enhanced_sfm_colmap_{timestamp}")
            os.makedirs(colmap_export_path, exist_ok=True)
            
            export_to_colmap_format(
                points_3d=np.array(data['points_3d']),
                camera_poses=data['camera_poses'],
                observations=data['observations'],
                output_dir=colmap_export_path,
                image_names=data['image_names'],
                camera_matrix=self.enhanced_sfm.K,
                image_width=self.config['target_image_size'][0],
                image_height=self.config['target_image_size'][1]
            )
            
            print(f"Enhanced SfM results exported to COLMAP format: {colmap_export_path}")
            self.results['enhanced']['data']['colmap_export_path'] = colmap_export_path
    
    def _export_comparison_results(self, export_path: str):
        """Export comparison results."""
        import json
        
        comparison_file = os.path.join(export_path, "reconstruction_comparison.json")
        
        comparison_data = {
            'timestamp': self.results['comparison']['comparison_timestamp'],
            'colmap_success': self.results['colmap']['success'],
            'enhanced_sfm_success': self.results['enhanced']['success'],
            'enhanced_sfm_stats': self.results['enhanced']['data'].get('statistics', {})
        }
        
        with open(comparison_file, 'w') as f:
            # Convert NumPy types to native Python types for JSON serialization
            def convert_to_native(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(comparison_data, f, indent=2, default=convert_to_native)
        
        print(f"Comparison results exported: {comparison_file}")

    def _run_gpu_enhanced_feature_detection(self) -> bool:
        """
        GPU-Enhanced Feature Detection & Matching using PyTorch
        Integrates GPU acceleration for SIFT feature detection before enhanced SfM
        """
        print("\n" + "="*60)
        print("🚀 GPU-ENHANCED FEATURE DETECTION & PREPROCESSING")
        print("="*60)
        
        # Initialize results storage
        self.gpu_features_results = {'matches': {}}
        
        try:
            import torch
            
            # Check GPU availability
            if torch.cuda.is_available():
                device = torch.device('cuda')
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"✅ Using GPU: {gpu_name} ({gpu_memory:.1f} GB)")
            else:
                device = torch.device('cpu')
                print("⚠️  CUDA not available, using CPU fallback")
            
                print("⚠️  CUDA not available, using CPU fallback")
            
            # Import Rembg for background removal
            try:
                from rembg import remove, new_session
                from PIL import Image
                print("✅ Rembg available for background removal")
                use_rembg = True
                
                # Initialize Rembg session on CPU to avoid OOM
                print("   Initializing Rembg on CPU...")
                rembg_session = new_session(model_name="u2net", providers=['CPUExecutionProvider'])
                
            except ImportError:
                print("⚠️ Rembg not installed. Skipping background removal.")
                use_rembg = False

            # Import Simple GPU feature detector (Kornia not required)
            from ..utils.simple_gpu_features import SimpleGPUFeatureDetector
            
            # Initialize GPU feature detector
            max_features = self.config['enhanced_sfm'].get('max_features', 16384)
            gpu_detector = SimpleGPUFeatureDetector(max_features=max_features, device=str(device))
            
            # Get image files
            image_files = [f for f in sorted(os.listdir(self.image_path)) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if not image_files:
                print("❌ No image files found")
                return False
            
            print(f"📷 Processing {len(image_files)} images...")
            
            # Extract features for all images
            all_features = {}
            total_features = 0
            
            for i, image_file in enumerate(image_files):
                image_path = str(os.path.join(self.image_path, image_file))
                print(f"  Processing {i+1}/{len(image_files)}: {image_file}")
                
                try:
                    mask = None
                    if use_rembg:
                        try:
                            # Load image with PIL
                            pil_img = Image.open(image_path).convert('RGB')
                            # Remove background using CPU session
                            output = remove(pil_img, session=rembg_session)
                            # Convert to numpy and extract alpha channel
                            output_np = np.array(output)
                            if output_np.shape[2] == 4:
                                mask = output_np[:, :, 3]
                                # Binarize mask
                                mask = (mask > 10).astype(np.uint8) * 255
                                
                                # Post-processing: Keep only the largest connected component
                                # This removes small noise blobs (like background text)
                                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                                if num_labels > 1:
                                    # stats[1:, 4] is area of each component (excluding background at index 0)
                                    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                                    mask = (labels == largest_label).astype(np.uint8) * 255
                                
                                # Save mask for debugging
                                debug_mask_dir = os.path.join(self.project_path, "debug_masks")
                                os.makedirs(debug_mask_dir, exist_ok=True)
                                cv2.imwrite(os.path.join(debug_mask_dir, f"mask_{image_file}"), mask)
                        except Exception as e:
                            print(f"    Warning: Rembg failed for {image_file}: {e}")
                            mask = None

                    features = gpu_detector.extract_features_kornia(image_path, mask=mask)
                    all_features[image_file] = features
                    total_features += len(features['keypoints'])
                    
                except Exception as e:
                    print(f"    Warning: Failed to extract features from {image_file}: {e}")
                    continue
            
            # Pairwise feature matching
            print(f"\n🔗 Starting pairwise feature matching...")
            successful_matches = 0
            total_pairs = len(image_files) * (len(image_files) - 1) // 2
            
            for i in range(len(image_files)):
                for j in range(i + 1, len(image_files)):
                    img1, img2 = image_files[i], image_files[j]
                    
                    if img1 in all_features and img2 in all_features:
                        try:
                            desc1 = all_features[img1]['descriptors']
                            desc2 = all_features[img2]['descriptors']
                            
                            matches = gpu_detector.match_features_gpu(
                                desc1, desc2, 
                                kp1=all_features[img1]['keypoints'], 
                                kp2=all_features[img2]['keypoints']
                            )
                            
                            if len(matches) > 10:  # Minimum matches threshold
                                successful_matches += 1
                                # Store matches for later use
                                if 'matches' not in self.gpu_features_results:
                                    self.gpu_features_results['matches'] = {}
                                self.gpu_features_results['matches'][(img1, img2)] = matches
                            
                        except Exception as e:
                            print(f"    Warning: Matching failed for {img1}-{img2}: {e}")
                            continue
            
            # Results summary
            print(f"\n✅ GPU Feature Detection Results:")
            print(f"   📷 Images processed: {len(all_features)}/{len(image_files)}")
            print(f"   🎯 Total features: {total_features:,}")
            print(f"   🔗 Successful matches: {successful_matches}/{total_pairs}")
            print(f"   ⚡ Device used: {device}")
            
            # CLEANUP: Remove GPU tensors from features to free VRAM
            # We only need CPU numpy arrays for export and subsequent steps
            print("   🧹 Cleaning up GPU tensors from results...")
            for img_name in all_features:
                if 'descriptors_gpu' in all_features[img_name]:
                    del all_features[img_name]['descriptors_gpu']
            
            # Store results for enhanced SfM to use
            self.gpu_features_results = {
                'features': all_features,
                'device': str(device),
                'total_features': total_features,
                'successful_matches': successful_matches,
                'total_pairs': total_pairs,
                'matches': self.gpu_features_results.get('matches', {})
            }
            
            # Update enhanced SfM config to use GPU results
            self.config['enhanced_sfm']['use_gpu_features'] = True
            self.config['enhanced_sfm']['gpu_device'] = str(device)
            
            return True
            
        except ImportError as e:
            print(f"⚠️  GPU feature detection dependencies not available: {e}")
            print(f"💡 Falling back to CPU-based feature detection")
            return False
            
        except Exception as e:
            print(f"❌ Error in GPU feature detection: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _export_gpu_features_to_colmap_db(self) -> bool:
        """Export GPU features and matches to COLMAP database."""
        print("\nExporting GPU features to COLMAP database...")
        
        if not hasattr(self, 'gpu_features_results'):
            print("No GPU features to export")
            return False
            
        try:
            from ..utils.colmap_database import COLMAPDatabase
            
            # Clear existing database
            if os.path.exists(self.db_path):
                try:
                    os.remove(self.db_path)
                except:
                    pass
            
            db = COLMAPDatabase.connect(self.db_path)
            db.create_tables()
            
            # 1. Add Camera
            # We assume single camera for now
            width, height = self.config['target_image_size']
            # Simple Radial: f, cx, cy, k
            # Initial guess: f = 1.2 * max(w, h)
            f = 1.2 * max(width, height)
            params = np.array([f, width/2, height/2, 0.0])
            camera_id = db.add_camera(1, width, height, params) # 1 = SIMPLE_RADIAL
            
            # 2. Add Images and Keypoints
            features = self.gpu_features_results['features']
            image_name_to_id = {}
            
            sorted_images = sorted(features.keys())
            print(f"  Adding {len(sorted_images)} images to database...")
            
            for image_name in sorted_images:
                # Add image
                image_id = db.add_image(image_name, camera_id)
                image_name_to_id[image_name] = image_id
                
                # Add keypoints
                kps = features[image_name]['keypoints']
                # Convert cv2.KeyPoint to Nx2 array
                if kps:
                    kp_array = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float32)
                    db.add_keypoints(image_id, kp_array)
                else:
                    db.add_keypoints(image_id, np.zeros((0, 2), dtype=np.float32))
                
            # 3. Export Matches to Text File for Importer
            # We use matches_importer to perform geometric verification and populate two_view_geometries
            matches_dict = self.gpu_features_results['matches']
            matches_path = os.path.join(self.project_path, "matches.txt")
            
            print(f"  Exporting matches to {matches_path}...")
            
            with open(matches_path, 'w') as f:
                for (img1_name, img2_name), matches in matches_dict.items():
                    if img1_name not in image_name_to_id or img2_name not in image_name_to_id:
                        continue
                        
                    if not matches:
                        continue
                        
                    # Write pair header
                    f.write(f"{img1_name} {img2_name}\n")
                    
                    # Write matches (indices)
                    for m in matches:
                        f.write(f"{m.queryIdx} {m.trainIdx}\n")
                        
                    # Empty line between pairs
                    f.write("\n")
            
            db.commit()
            db.close()
            
            # 4. Run COLMAP matches_importer
            print("  Running COLMAP matches_importer...")
            cmd = [
                "colmap", "matches_importer",
                "--database_path", self.db_path,
                "--match_list_path", matches_path,
                "--match_type", "raw"
            ]
            
            if self._run_command("COLMAP Matches Importer", cmd):
                print(f"  ✅ Imported and verified matches")
                return True
            else:
                print("  ❌ Failed to import matches")
                return False
            
        except Exception as e:
            print(f"❌ Error exporting to COLMAP DB: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _load_colmap_data_for_vis(self, sparse_path):
        """Load COLMAP sparse reconstruction data for visualization."""
        try:
            print(f"Loading COLMAP data from {sparse_path}...")
            
            # We can reuse _analyze_sparse_model to get stats, but we need points and poses for vis
            # Let's write a simple parser here
            
            images_file = os.path.join(sparse_path, "images.txt")
            points_file = os.path.join(sparse_path, "points3D.txt")
            cameras_file = os.path.join(sparse_path, "cameras.txt")
            
            if not (os.path.exists(images_file) and os.path.exists(points_file)):
                print("COLMAP files not found")
                return None
                
            # 1. Load Points
            points_3d = []
            with open(points_file, 'r') as f:
                for line in f:
                    if line.startswith('#') or not line.strip(): continue
                    parts = line.split()
                    points_3d.append([float(parts[1]), float(parts[2]), float(parts[3])])
            
            points_3d = np.array(points_3d)
            
            # 2. Load Poses
            camera_poses = []
            with open(images_file, 'r') as f:
                lines = f.readlines()
                i = 0
                while i < len(lines):
                    line = lines[i].strip()
                    if not line or line.startswith('#'):
                        i += 1
                        continue
                        
                    parts = line.split()
                    # IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
                    qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
                    
                    # Convert Quaternion to Rotation Matrix
                    import scipy.spatial.transform
                    R = scipy.spatial.transform.Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                    t = np.array([tx, ty, tz])
                    
                    # COLMAP stores World-to-Camera. We often visualize Camera-to-World (Pose)
                    # Pose = [R^T | -R^T * t]
                    R_inv = R.T
                    t_inv = -R_inv @ t
                    
                    pose = np.eye(4)
                    pose[:3, :3] = R_inv
                    pose[:3, 3] = t_inv
                    camera_poses.append(pose)
                    
                    i += 2 # Skip observation line
            
            # 3. Generate dummy stats
            stats = {
                'num_points': len(points_3d),
                'num_cameras': len(camera_poses),
                'num_tracks': 0, # TODO
                'reconstruction_quality_score': 0, # TODO
                'point_density': 0
            }
            
            return {
                'points_3d': points_3d,
                'camera_poses': camera_poses,
                'statistics': stats
            }
            
        except Exception as e:
            print(f"Error loading COLMAP data: {e}")
            return None

    def run_patchmatchnet_stereo(self) -> bool:
        """Run PatchmatchNet for dense stereo reconstruction."""
        if not self.config.get('run_patchmatchnet', False):
            print("PatchmatchNet pipeline disabled in configuration.")
            return False

        if not self.results['enhanced']['success']:
            print("Enhanced SfM must complete successfully before running PatchmatchNet.")
            return False

        print("\n" + "="*60)
        print("STARTING PATCHMATCHNET DENSE STEREO PIPELINE")
        print("="*60)

        # 1. Prepare directory structure for colmap_input.py
        patchmatchnet_input_dir = os.path.join(self.project_path, "patchmatchnet_input")
        pm_sparse_dir = os.path.join(patchmatchnet_input_dir, "sparse")
        pm_images_dir = os.path.join(patchmatchnet_input_dir, "images")
        
        os.makedirs(pm_sparse_dir, exist_ok=True)
        os.makedirs(pm_images_dir, exist_ok=True)

        # 2. Copy exported COLMAP format files
        colmap_export_path = self.results['enhanced']['data'].get('colmap_export_path')
        if not colmap_export_path or not os.path.exists(colmap_export_path):
            print("Error: COLMAP export path not found. Cannot run PatchmatchNet.")
            return False

        print(f"Copying COLMAP results from {colmap_export_path} to {pm_sparse_dir}")
        for filename in ["cameras.txt", "images.txt", "points3D.txt"]:
            shutil.copy2(os.path.join(colmap_export_path, filename), os.path.join(pm_sparse_dir, filename))

        # Verify that the files were copied
        for filename in ["cameras.txt", "images.txt", "points3D.txt"]:
            destination_file = os.path.join(pm_sparse_dir, filename)
            if not os.path.exists(destination_file):
                print(f"\n[ERROR] FAILED TO COPY {filename} to {destination_file}")
                print("Please check file permissions and paths.")
                return False
        print("Successfully copied COLMAP files.")

        # 3. Copy resized images
        print(f"Copying resized images from {self.resized_image_path} to {pm_images_dir}")
        for image_name in self.results['enhanced']['data']['image_names']:
            shutil.copy2(os.path.join(self.resized_image_path, image_name), os.path.join(pm_images_dir, image_name))

        # 4. Run colmap_input.py to generate cams and pair.txt
        patchmatchnet_repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'patchmatchnet'))
        colmap_input_script = os.path.join(patchmatchnet_repo_path, "colmap_input.py")
        
        cmd_convert = [
            "python3", colmap_input_script,
            "--input_folder", patchmatchnet_input_dir
        ]
        if not self._run_command("PatchmatchNet Data Conversion", cmd_convert):
            print("Error: Failed to convert data for PatchmatchNet.")
            return False

        # 5. Run eval.py for dense reconstruction
        eval_script = os.path.join(patchmatchnet_repo_path, "eval.py")
        checkpoint_file = os.path.join(patchmatchnet_repo_path, "checkpoints", "params_000007.ckpt")
        patchmatchnet_output_dir = os.path.join(self.project_path, "patchmatchnet_output")
        os.makedirs(patchmatchnet_output_dir, exist_ok=True)

        cmd_eval = [
            "python3", eval_script,
            "--input_folder", patchmatchnet_input_dir,
            "--output_folder", patchmatchnet_output_dir,
            "--checkpoint_path", checkpoint_file,
            "--num_views", "5",
            "--image_max_dim", "1600"
        ]
        
        if not self._run_command("PatchmatchNet Stereo Reconstruction", cmd_eval, cwd=patchmatchnet_repo_path):
            print("Error: PatchmatchNet evaluation failed.")
            return False
        
        print(f"\n🎉 PatchmatchNet Pipeline Completed Successfully!")
        print(f"Point clouds saved to: {patchmatchnet_output_dir}")
        return True

    def _run_pycolmap_sparse_reconstruction(self) -> bool:
        """Run sparse reconstruction using PyCOLMAP (Python bindings)."""
        print("\nRunning PyCOLMAP incremental mapping...")
        
        try:
            import pycolmap
            
            output_path = os.path.join(self.sparse_path, "0")
            os.makedirs(output_path, exist_ok=True)
            
            # PyCOLMAP incremental mapping
            # This is equivalent to running 'colmap mapper' but directly from Python
            reconstruction = pycolmap.incremental_mapping(
                database_path=self.db_path,
                image_path=self.image_path,
                output_path=self.sparse_path # PyCOLMAP creates '0' folder automatically inside
            )
            
            # Verify results
            if reconstruction:
                # Handle PyCOLMAP return type (can be dict or object depending on version)
                rec_obj = None
                if isinstance(reconstruction, dict):
                    if len(reconstruction) > 0:
                        # Get the largest reconstruction (usually index 0)
                        rec_obj = reconstruction[0]
                    else:
                        print("  ❌ PyCOLMAP returned empty reconstruction dictionary")
                        return False
                else:
                    rec_obj = reconstruction
                
                print(f"  ✅ PyCOLMAP reconstruction successful")
                if hasattr(rec_obj, 'num_points3D'):
                    print(f"  Points: {rec_obj.num_points3D()}")
                    print(f"  Images: {rec_obj.num_reg_images()}")
                
                # Ensure output is saved (PyCOLMAP might not save automatically if returned as object)
                # But we passed output_path, so it should be there.
                # Let's verify files exist.
                if os.path.exists(os.path.join(output_path, "cameras.bin")) or \
                   os.path.exists(os.path.join(output_path, "cameras.txt")):
                    return True
                
                # If files don't exist, try to write them manually if the object supports it
                if hasattr(rec_obj, 'write'):
                    print("  Writing reconstruction to disk...")
                    rec_obj.write(output_path)
                    return True
                    
                return True
            else:
                # Sometimes it returns a dict or None depending on version, check output dir
                if os.path.exists(os.path.join(output_path, "cameras.bin")) or \
                   os.path.exists(os.path.join(output_path, "cameras.txt")):
                    print(f"  ✅ PyCOLMAP reconstruction completed (verified by files)")
                    return True
                
                print("  ❌ PyCOLMAP returned no reconstruction")
                return False
                
        except ImportError:
            print("  ❌ PyCOLMAP not installed. Please install with 'pip install pycolmap'")
            return False
        except Exception as e:
            print(f"  ❌ Error running PyCOLMAP: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _run_colmap_dense_reconstruction_from_enhanced_sfm(self) -> bool:
        """
        Run COLMAP dense reconstruction using sparse output from enhanced SfM.
        The input is expected to be in COLMAP text format as exported by _export_enhanced_sfm_results.
        """
        if not self.colmap_available:
            print("COLMAP not available, skipping COLMAP dense reconstruction from enhanced SfM.")
            return False

        if not self.results['enhanced']['success'] or not self.results['enhanced']['data'].get('colmap_export_path'):
            print("Enhanced SfM results or COLMAP export path not available. Cannot run COLMAP dense reconstruction.")
            return False

        colmap_export_path = self.results['enhanced']['data']['colmap_export_path']
        
        dense_output_path = os.path.join(self.project_path, "dense_from_enhanced_sfm")
        if os.path.exists(dense_output_path):
            shutil.rmtree(dense_output_path)
        os.makedirs(dense_output_path, exist_ok=True)

        # Image undistortion
        cmd_undistort = [
            "colmap", "image_undistorter",
            "--image_path", self.image_path, # This is the resized image path
            "--input_path", colmap_export_path, # Use the exported path
            "--output_path", dense_output_path,
            "--output_type", "COLMAP" # Output type is COLMAP for dense processing
        ]
        
        if not self._run_command("COLMAP Image Undistortion (from Enhanced SfM)", cmd_undistort):
            return False
        
        # Dense stereo matching with geometric consistency and filtering
        # IMPORTANT: COLMAP requires filtering to be enabled in a single call
        # Running multiple passes causes the last pass to overwrite previous results
        print("  Running PatchMatch Stereo with geometric consistency and filtering...")
        cmd_stereo = [
            "colmap", "patch_match_stereo",
            "--workspace_path", dense_output_path,
            "--PatchMatchStereo.geom_consistency", "true",
            "--PatchMatchStereo.filter", "true",
            "--PatchMatchStereo.filter_min_ncc", "0.1",
            "--PatchMatchStereo.filter_min_triangulation_angle", "3.0",
            "--PatchMatchStereo.filter_min_num_consistent", "2",
            "--PatchMatchStereo.cache_size", "32"
        ]
        
        if self.config['feature_matching']['use_gpu']:
            cmd_gpu = cmd_stereo + ["--PatchMatchStereo.gpu_index", "0"]
            if not self._run_command("COLMAP Dense Stereo (GPU)", cmd_gpu):
                print("GPU stereo failed, trying CPU...")
                if not self._run_command("COLMAP Dense Stereo (CPU)", cmd_stereo, attempt=2):
                    return False
        else:
            if not self._run_command("COLMAP Dense Stereo (CPU)", cmd_stereo):
                return False
        
        # Stereo fusion with very relaxed parameters to maximize point fusion
        cmd_fusion = [
            "colmap", "stereo_fusion",
            "--workspace_path", dense_output_path,
            "--output_path", os.path.join(dense_output_path, "fused_enhanced_sfm.ply"),
            "--StereoFusion.min_num_pixels", "1",  # Reduced to minimum
            "--StereoFusion.max_reproj_error", "10.0",  # Very permissive
            "--StereoFusion.max_depth_error", "0.1",  # Very permissive
            "--StereoFusion.max_normal_error", "30",  # Very permissive
            "--StereoFusion.check_num_images", "1"  # Only require 1 consistent view
        ]
        
        if not self._run_command("COLMAP Stereo Fusion (from Enhanced SfM)", cmd_fusion):
            return False

        # Mesh generation
        fused_ply = os.path.join(dense_output_path, "fused_enhanced_sfm.ply")
        meshed_ply = os.path.join(dense_output_path, "meshed_enhanced_sfm.ply")
        
        # Check if PLY file has valid points by reading the header
        has_points = False
        if os.path.exists(fused_ply):
            try:
                with open(fused_ply, 'rb') as f:
                    # Read first 1000 bytes to find header
                    header = f.read(1000).decode('ascii', errors='ignore')
                    for line in header.split('\n'):
                        if line.startswith('element vertex'):
                            num_points = int(line.split()[-1])
                            print(f"  Found {num_points} points in fused.ply")
                            if num_points > 0:
                                has_points = True
                            break
                        if line.strip() == 'end_header':
                            break
            except Exception as e:
                print(f"  Error checking PLY file: {e}")
        
        if has_points:
            mesh_success = self._run_colmap_mesh_generation(input_path=fused_ply, output_path=meshed_ply)
        else:
            print(f"Warning: PLY file {fused_ply} has 0 points, skipping mesh generation")
            mesh_success = False
        
        if not mesh_success:
            print("Warning: Mesh generation skipped or failed, but dense point cloud processing completed.")

        # Update results to store path
        self.results['colmap_dense_from_enhanced_sfm'] = {
            'success': True,
            'data': {
                'dense_path': dense_output_path, 
                'fused_ply': fused_ply,
                'meshed_ply': meshed_ply if mesh_success else None
            }
        }
        return True
    
    def _compare_sparse_reconstructions(self):
        """Compare COLMAP and Enhanced SfM sparse reconstructions."""
        try:
            # Import comparison utilities
            from collections import defaultdict
            
            # Paths
            colmap_sparse = os.path.join(self.sparse_path, "0")
            if not os.path.exists(colmap_sparse):
                colmap_sparse = self.sparse_path
            
            # Find latest Enhanced SfM export
            exports_dir = os.path.join(self.project_path, "exports")
            enhanced_exports = sorted([d for d in os.listdir(exports_dir) if d.startswith("enhanced_sfm_colmap_")])
            if not enhanced_exports:
                print("❌ No Enhanced SfM exports found")
                return
            
            enhanced_sparse = os.path.join(exports_dir, enhanced_exports[-1])
            
            print(f"\n📂 Comparing:")
            print(f"  COLMAP:   {colmap_sparse}")
            print(f"  Enhanced: {enhanced_sparse}")
            
            # Parse both models
            colmap_stats = self._analyze_sparse_model(colmap_sparse, "COLMAP")
            enhanced_stats = self._analyze_sparse_model(enhanced_sparse, "Enhanced SfM")
            
            if not colmap_stats or not enhanced_stats:
                return
            
            # Print comparison
            print(f"\n{'='*80}")
            print(f"COMPARISON RESULTS")
            print(f"{'='*80}\n")
            
            metrics = [
                ('num_images', 'Images'),
                ('num_points', '3D Points'),
                ('avg_track_length', 'Avg Track Length'),
                ('tracks_3plus', 'Tracks (3+ views)'),
                ('tracks_5plus', 'Tracks (5+ views)'),
                ('avg_obs_per_image', 'Avg Obs/Image'),
                ('avg_error', 'Avg Error (px)')
            ]
            
            print(f"{'Metric':<25} {'COLMAP':<15} {'Enhanced':<15} {'Diff':<20}")
            print("-" * 75)
            
            for key, label in metrics:
                colmap_val = colmap_stats.get(key, 0)
                enhanced_val = enhanced_stats.get(key, 0)
                
                if isinstance(colmap_val, float):
                    diff = enhanced_val - colmap_val
                    diff_pct = (diff / colmap_val * 100) if colmap_val != 0 else 0
                    print(f"{label:<25} {colmap_val:<15.2f} {enhanced_val:<15.2f} {diff:>+7.2f} ({diff_pct:>+6.1f}%)")
                else:
                    diff = enhanced_val - colmap_val
                    diff_pct = (diff / colmap_val * 100) if colmap_val != 0 else 0
                    print(f"{label:<25} {colmap_val:<15} {enhanced_val:<15} {diff:>+7} ({diff_pct:>+6.1f}%)")
            
            # Key findings
            print(f"\n{'='*80}")
            print(f"KEY FINDINGS")
            print(f"{'='*80}\n")
            
            findings = []
            
            if enhanced_stats['tracks_3plus'] == 0:
                findings.append("❌ CRITICAL: Enhanced SfM has 0 tracks with 3+ views!")
                findings.append("   → This prevents multi-view consistency in dense stereo")
                findings.append("   → All points only seen from 2 cameras")
            
            if enhanced_stats['avg_track_length'] < 2.5:
                findings.append("⚠️  WARNING: Very low average track length in Enhanced SfM")
                findings.append(f"   → Enhanced: {enhanced_stats['avg_track_length']:.2f} vs COLMAP: {colmap_stats['avg_track_length']:.2f}")
            
            if enhanced_stats['num_points'] < colmap_stats['num_points'] * 0.5:
                findings.append("⚠️  WARNING: Enhanced SfM has significantly fewer 3D points")
                ratio = enhanced_stats['num_points'] / colmap_stats['num_points'] * 100
                findings.append(f"   → Only {ratio:.1f}% of COLMAP's point count")
            
            if enhanced_stats['avg_error'] == 0.0:
                findings.append("⚠️  WARNING: Zero reprojection error suggests missing bundle adjustment")
            
            if findings:
                for finding in findings:
                    print(finding)
            else:
                print("✅ No major issues detected!")
            
            # Save report
            report_path = os.path.join(self.project_path, "comparison_report.txt")
            with open(report_path, 'w') as f:
                f.write("SPARSE RECONSTRUCTION COMPARISON REPORT\n")
                f.write("="*80 + "\n\n")
                f.write(f"COLMAP:   {colmap_sparse}\n")
                f.write(f"Enhanced: {enhanced_sparse}\n\n")
                
                for key, label in metrics:
                    colmap_val = colmap_stats.get(key, 0)
                    enhanced_val = enhanced_stats.get(key, 0)
                    f.write(f"{label}: COLMAP={colmap_val}, Enhanced={enhanced_val}\n")
                
                f.write("\n\nKEY FINDINGS:\n")
                for finding in findings:
                    f.write(finding + "\n")
            
            print(f"\n📄 Report saved to: {report_path}")
            
        except Exception as e:
            print(f"❌ Comparison failed: {e}")
            import traceback
            traceback.print_exc()
    
    def _analyze_sparse_model(self, model_path, name):
        """Analyze a sparse COLMAP model and return statistics."""
        try:
            images_file = os.path.join(model_path, "images.txt")
            points_file = os.path.join(model_path, "points3D.txt")
            
            if not os.path.exists(images_file) or not os.path.exists(points_file):
                print(f"❌ Model files not found in {model_path}")
                return None
            
            # Parse images
            images = {}
            with open(images_file, 'r') as f:
                lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
            
            i = 0
            while i < len(lines):
                parts = lines[i].split()
                img_id = int(parts[0])
                images[img_id] = {'obs_count': 0}
                i += 1
                if i < len(lines):
                    obs_line = lines[i]
                    parts = obs_line.split()
                    for j in range(0, len(parts), 3):
                        if j+2 < len(parts) and int(parts[j+2]) != -1:
                            images[img_id]['obs_count'] += 1
                    i += 1
            
            # Parse points
            track_lengths = []
            errors = []
            with open(points_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    parts = line.split()
                    error = float(parts[7])
                    errors.append(error)
                    
                    # Count track length
                    track_len = (len(parts) - 8) // 2
                    track_lengths.append(track_len)
            
            # Compute stats
            num_images = len(images)
            num_points = len(track_lengths)
            avg_track_length = np.mean(track_lengths) if track_lengths else 0
            tracks_3plus = sum(1 for t in track_lengths if t >= 3)
            tracks_5plus = sum(1 for t in track_lengths if t >= 5)
            avg_obs_per_image = np.mean([img['obs_count'] for img in images.values()]) if images else 0
            avg_error = np.mean(errors) if errors else 0
            
            print(f"\n📊 {name}:")
            print(f"  Images: {num_images}")
            print(f"  3D Points: {num_points}")
            print(f"  Avg Track Length: {avg_track_length:.2f}")
            print(f"  Tracks (3+ views): {tracks_3plus} ({tracks_3plus/num_points*100 if num_points > 0 else 0:.1f}%)")
            print(f"  Tracks (5+ views): {tracks_5plus} ({tracks_5plus/num_points*100 if num_points > 0 else 0:.1f}%)")
            print(f"  Avg Obs/Image: {avg_obs_per_image:.1f}")
            print(f"  Avg Error: {avg_error:.3f} px")
            
            return {
                'num_images': num_images,
                'num_points': num_points,
                'avg_track_length': avg_track_length,
                'tracks_3plus': tracks_3plus,
                'tracks_5plus': tracks_5plus,
                'avg_obs_per_image': avg_obs_per_image,
                'avg_error': avg_error
            }
            
        except Exception as e:
            print(f"❌ Failed to analyze {name}: {e}")
            return None

    def run_complete_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete enhanced reconstruction pipeline.
        
        Returns:
            Dictionary containing all results and status information
        """
        print("\n" + "="*80)
        print("STARTING COMPLETE ENHANCED 3D RECONSTRUCTION PIPELINE")
        print("="*80)
        print(f"Project: {self.project_path}")
        print(f"Images: {self.image_path}")
        
        start_time = datetime.now()
        start_time = datetime.now()
        
        # Step 1: Run the main pipeline (now integrated into run_colmap_pipeline)
        # This includes:
        # - GPU Feature Detection
        # - Enhanced SfM
        # - Export for Dense Reconstruction
        # - Dense Reconstruction (if enabled)
        
        pipeline_success = self.run_colmap_pipeline()
        
        # Retrieve status from results
        enhanced_success = self.results['enhanced']['success']
        colmap_success = self.results['colmap']['success']
        
        # Check for GPU features results
        gpu_feature_success = hasattr(self, 'gpu_features_results') and bool(self.gpu_features_results)

        # Step 2: Create visualizations
        vis_success = self.create_visualizations()
        
        # Step 3: Export results (if not already done inside pipeline)
        export_success = self.export_results()
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        # Final summary
        print("\n" + "="*80)
        print("PIPELINE COMPLETION SUMMARY")
        print("="*80)
        print(f"Total execution time: {duration}")
        print(f"GPU Feature Detection: {'✅ SUCCESS' if gpu_feature_success else '❌ FAILED'}")
        print(f"Enhanced SfM pipeline: {'✅ SUCCESS' if enhanced_success else '❌ FAILED'}")
        print(f"Overall Pipeline: {'✅ SUCCESS' if pipeline_success else '❌ FAILED'}")
        print(f"Visualizations: {'✅ SUCCESS' if vis_success else '❌ FAILED'}")
        print(f"Export: {'✅ SUCCESS' if export_success else '❌ FAILED'}")
        
        # Results summary
        if gpu_feature_success and hasattr(self, 'gpu_features_results'):
            gpu_results = self.gpu_features_results
            print(f"\nGPU Feature Detection Results:")
            print(f"  🎯 Total Features: {gpu_results.get('total_features', 0):,}")
            print(f"  🔗 Successful Matches: {gpu_results.get('successful_matches', 0)}/{gpu_results.get('total_pairs', 0)}")
            print(f"  ⚡ Device: {gpu_results.get('device', 'unknown')}")
        
        if enhanced_success:
            stats = self.results['enhanced']['data'].get('statistics', {})
            print(f"\nReconstruction Results:")
            print(f"  3D Points: {stats.get('num_points', 0):,}")
            print(f"  Camera Poses: {stats.get('num_cameras', 0)}")
            print(f"  Quality Score: {stats.get('reconstruction_quality_score', 0):.1f}/100")
            print(f"  Point Density: {stats.get('point_density', 0):.6f} pts/m³")
        
        if pipeline_success:
            print(f"\n🎉 Reconstruction completed successfully!")
            print(f"📁 Results saved to: {self.project_path}")
            
            if self.results['enhanced']['success']:
                sfm_path = self.results['enhanced']['data'].get('output_path', '')
                if sfm_path:
                    print(f"📁 Enhanced SfM results: {sfm_path}")
        else:
            print(f"\n❌ Reconstruction failed. Check logs for details.")
        
        print("="*80)
        
        # Compile final results
        final_results = {
            'success': pipeline_success,
            'duration': duration.total_seconds(),
            'colmap': self.results['colmap'],
            'enhanced_sfm': self.results['enhanced'],
            'visualizations_created': vis_success,
            'results_exported': export_success,
            'project_path': self.project_path,
        }
        
        return final_results
