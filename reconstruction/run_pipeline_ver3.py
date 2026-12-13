#!/usr/bin/env python3
"""
Enhanced 3D Reconstruction Pipeline Ver 3.0

A comprehensive Structure from Motion (SfM) pipeline that combines:
- COLMAP's robust algorithms
- Custom enhanced SfM implementation with advanced features
- Comprehensive visualization and analysis tools
- Modular, extensible architecture

This version features a completely modularized codebase with separate
components for algorithms, visualization, and utilities.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import numpy as np

# Add enhanced_sfm package to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhanced_sfm import ColmapPipelineVer3


def check_dependencies():
    """Check for required dependencies."""
    missing_deps = []
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError:
        missing_deps.append("opencv-python")
    
    try:
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
    except ImportError:
        missing_deps.append("numpy")
    
    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError:
        missing_deps.append("matplotlib")
    
    try:
        import scipy
        print(f"✓ SciPy {scipy.__version__}")
    except ImportError:
        missing_deps.append("scipy")
    
    # Check for COLMAP
    if subprocess.run(['which', 'colmap'], capture_output=True).returncode == 0:
        print("✓ COLMAP available")
    else:
        print("⚠ COLMAP not found (will use enhanced SfM only)")
    
    if missing_deps:
        print(f"\\n❌ Missing dependencies: {', '.join(missing_deps)}")
        print("Install with: pip install " + " ".join(missing_deps))
        return False
    
    print("✅ All dependencies satisfied")
    return True


def get_pipeline_config(args):
    """Create pipeline configuration from command line arguments."""
    config = {
        'run_colmap': not args.enhanced_only,
        # Pipeline modes
        'run_enhanced_sfm': args.enhanced_only or (not args.colmap and not args.hybrid), # Run pure enhanced if explicitly requested OR if no other mode selected
        'use_traditional_colmap': args.colmap,
        'run_hybrid': args.hybrid,
        'create_visualizations': not args.no_viz,
        'export_results': not args.no_export,
        'comparison_enabled': not args.enhanced_only,
        'resize_images': not args.no_resize,
        'target_image_size': (args.width, args.height),
        'max_images': args.max_images,
        
        'feature_extraction': {
            'use_gpu': not args.cpu_only,
            'max_num_features': args.max_features,
            'num_threads': args.threads
        },
        
        'feature_matching': {
            'use_gpu': not args.cpu_only,
            'max_ratio': 0.9
        },
        
        'enhanced_sfm': {
            'feature_algorithm': args.feature_algorithm,
            'max_features': args.enhanced_features,
            'bundle_adjustment': args.enable_ba,  # Changed: now requires --enable-ba flag
            'outlier_removal': True,
            'geometric_verification': True,
            'multiscale': args.multiscale
        },
        
        'visualization': {
            'create_all_plots': True,
            'interactive_viewer': args.interactive,
            'save_format': args.plot_format,
            'dpi': 300
        }
    }
    
    # Conditional settings
    if args.fast:
        config['enhanced_sfm']['max_features'] = 1000
        config['feature_extraction']['max_num_features'] = 8192
        config['enhanced_sfm']['bundle_adjustment'] = False
        
    if args.high_quality:
        config['enhanced_sfm']['max_features'] = 5000
        config['feature_extraction']['max_num_features'] = 32768
        config['target_image_size'] = (1600, 1200)
        config['enhanced_sfm']['multiscale'] = True
    
    return config


def validate_inputs(args):
    """Validate input arguments."""
    # Check image folder
    if not os.path.exists(args.image_folder):
        print(f"❌ Error: Image folder '{args.image_folder}' does not exist")
        return False
    
    # Check for images
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend([f for f in os.listdir(args.image_folder) if f.endswith(ext)])
    
    if not image_files:
        print(f"❌ Error: No image files found in '{args.image_folder}'")
        print(f"Supported formats: {', '.join(image_extensions)}")
        return False
    
    if len(image_files) < 2:
        print(f"❌ Error: Need at least 2 images for reconstruction. Found {len(image_files)}")
        return False
    
    print(f"✅ Found {len(image_files)} images in '{args.image_folder}'")
    
    # Validate max_images
    if args.max_images and args.max_images > len(image_files):
        print(f"⚠ Warning: --max-images ({args.max_images}) is greater than available images ({len(image_files)})")
        args.max_images = len(image_files)
    
    return True


def setup_output_directory(args):
    """Set up output directory."""
    image_folder = os.path.abspath(args.image_folder)
    folder_name = os.path.basename(image_folder.rstrip('/'))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Create project folder name
    if args.output:
        project_folder = os.path.abspath(args.output)
    else:
        project_folder = os.path.join(base_dir, f"{folder_name}_enhanced_reconstruction")
    
    print(f"📁 Input images: {image_folder}")
    print(f"📁 Output directory: {project_folder}")
    
    # Handle existing directory
    if os.path.exists(project_folder):
        if args.clean:
            print(f"🗑️ Cleaning existing directory: {project_folder}")
            import shutil
            shutil.rmtree(project_folder)
        elif not args.force:
            response = input(f"Directory '{project_folder}' exists. Continue? [y/N]: ")
            if response.lower() not in ['y', 'yes']:
                print("Aborted by user")
                return None, None
    
    return image_folder, project_folder


def print_pipeline_info(config):
    """Print pipeline configuration information."""
    print("\\n" + "="*60)
    print("ENHANCED 3D RECONSTRUCTION PIPELINE v3.0")
    print("="*60)
    print("Pipeline Configuration:")
    print(f"  🔧 COLMAP Integration: {'✅' if config['run_colmap'] else '❌'}")
    print(f"  🚀 Enhanced SfM: {'✅' if config['run_enhanced_sfm'] else '❌'}")
    print(f"  📊 Visualizations: {'✅' if config['create_visualizations'] else '❌'}")
    print(f"  📤 Export Results: {'✅' if config['export_results'] else '❌'}")
    print(f"  🖼️ Image Resizing: {'✅' if config['resize_images'] else '❌'}")
    
    if config['resize_images']:
        w, h = config['target_image_size']
        print(f"     Target Size: {w}x{h}")
    
    print(f"\\nFeature Processing:")
    print(f"  🎯 Algorithm: {config['enhanced_sfm']['feature_algorithm']}")
    print(f"  🔢 Max Features: {config['enhanced_sfm']['max_features']}")
    print(f"  ⚡ GPU Acceleration: {'✅' if config['feature_extraction']['use_gpu'] else '❌'}")
    print(f"  🎛️ Bundle Adjustment: {'✅' if config['enhanced_sfm']['bundle_adjustment'] else '❌'}")
    print(f"  🔍 Multi-scale: {'✅' if config['enhanced_sfm'].get('multiscale', False) else '❌'}")
    
    print("="*60)


def main():
    """Main pipeline execution function."""
    parser = argparse.ArgumentParser(
        description='Enhanced 3D Reconstruction Pipeline v3.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Basic reconstruction
  python run_pipeline_ver3.py /path/to/images
  
  # High quality with custom output
  python run_pipeline_ver3.py /path/to/images --high-quality --output /path/to/output
  
  # Fast reconstruction with limited images
  python run_pipeline_ver3.py /path/to/images --fast --max-images 20
  
  # Enhanced SfM only (no COLMAP)
  python run_pipeline_ver3.py /path/to/images --enhanced-only
  
  # With interactive visualization
  python run_pipeline_ver3.py /path/to/images --interactive
        '''
    )
    
    # Required arguments
    parser.add_argument('image_folder', help='Path to folder containing input images')
    
    # Optional arguments
    parser.add_argument('--output', '-o', help='Output directory path')
    parser.add_argument('--clean', action='store_true', 
                       help='Delete existing output directory')
    parser.add_argument('--force', action='store_true',
                       help='Continue without prompting if output exists')
    
    # Pipeline control
    parser.add_argument('--enhanced-only', action='store_true',
                       help='Run only enhanced SfM (skip COLMAP)')
    parser.add_argument('--colmap', action='store_true',
                       help='Use traditional COLMAP pipeline instead of Enhanced SfM')
    parser.add_argument('--hybrid', action='store_true',
                       help='Use Hybrid pipeline (GPU features + COLMAP Mapper)')
    parser.add_argument('--no-viz', action='store_true',
                       help='Skip visualization generation')
    parser.add_argument('--no-export', action='store_true',
                       help='Skip result export')
    parser.add_argument('--interactive', action='store_true',
                       help='Enable interactive visualization')
    
    # Image processing
    parser.add_argument('--no-resize', action='store_true',
                       help='Use original image sizes')
    parser.add_argument('--width', type=int, default=800,
                       help='Target image width (default: 800)')
    parser.add_argument('--height', type=int, default=600,
                       help='Target image height (default: 600)')
    parser.add_argument('--max-images', type=int,
                       help='Limit number of images to process')
    
    # Feature processing
    parser.add_argument('--feature-algorithm', choices=['SIFT', 'ORB', 'AKAZE'],
                       default='SIFT', help='Feature detection algorithm')
    parser.add_argument('--max-features', type=int, default=16384,
                       help='Max features for COLMAP (default: 16384)')
    parser.add_argument('--enhanced-features', type=int, default=16384,
                       help='Max features for enhanced SfM (default: 16384)')
    parser.add_argument('--cpu-only', action='store_true',
                       help='Force CPU-only processing')
    parser.add_argument('--threads', type=int, default=2,
                       help='Number of threads for feature extraction')
    parser.add_argument('--enable-ba', action='store_true',
                       help='Enable bundle adjustment (may freeze on large datasets)')
    parser.add_argument('--multiscale', action='store_true',
                       help='Enable multi-scale feature extraction')
    
    # Quality presets
    parser.add_argument('--fast', action='store_true',
                       help='Fast reconstruction preset (lower quality)')
    parser.add_argument('--high-quality', action='store_true',
                       help='High quality preset (slower, better results)')
    
    # Visualization
    parser.add_argument('--plot-format', choices=['png', 'jpg', 'pdf'],
                       default='png', help='Plot output format')
    
    # Debugging
    parser.add_argument('--check-deps', action='store_true',
                       help='Check dependencies and exit')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Handle special modes
    if args.check_deps:
        check_dependencies()
        return 0
    
    # Check dependencies first
    print("Checking dependencies...")
    if not check_dependencies():
        return 1
    
    # Validate inputs
    print("\\nValidating inputs...")
    if not validate_inputs(args):
        return 1
    
    # Set up directories
    print("\\nSetting up directories...")
    image_folder, project_folder = setup_output_directory(args)
    if not project_folder:
        return 1
    
    # Create configuration
    config = get_pipeline_config(args)
    
    # Print configuration
    print_pipeline_info(config)
    
    # Initialize and run pipeline
    try:
        print(f"\\n🚀 Initializing pipeline...")
        pipeline = ColmapPipelineVer3(
            project_path=project_folder,
            image_path=image_folder,
            config=config
        )
        
        print(f"\\n▶️ Starting reconstruction...")
        start_time = datetime.now()
        
        results = pipeline.run_complete_pipeline()
        
        end_time = datetime.now()
        total_time = end_time - start_time
        
        # Final summary
        print(f"\\n" + "="*80)
        print("FINAL RESULTS SUMMARY")
        print("="*80)
        print(f"⏱️ Total execution time: {total_time}")
        print(f"📊 Overall success: {'✅ SUCCESS' if results['success'] else '❌ FAILED'}")
        
        if results['success']:
            print(f"\\n📁 All results saved to: {project_folder}")
            
            # Show key metrics
            if results['enhanced_sfm']['success']:
                stats = results['enhanced_sfm']['data']['statistics']
                print(f"\\n📈 Reconstruction Metrics:")
                print(f"   3D Points: {stats.get('num_points', 0):,}")
                print(f"   Cameras: {stats.get('num_cameras', 0)}")
                print(f"   Quality Score: {stats.get('reconstruction_quality_score', 0):.1f}/100")
                print(f"   Feature Tracks: {stats.get('num_tracks', 0):,}")
            
            print(f"\\n🎉 Reconstruction completed successfully!")
            
            # Suggest next steps
            print(f"\\n📋 Next steps:")
            if results['enhanced_sfm']['success']:
                enhanced_path = results['enhanced_sfm']['data']['output_path']
                print(f"   • View enhanced SfM results: {enhanced_path}")
                
                # Check for PLY files
                ply_files = [f for f in os.listdir(enhanced_path) if f.endswith('.ply')]
                if ply_files:
                    print(f"   • Open PLY file in viewer: {os.path.join(enhanced_path, ply_files[0])}")
            
            if os.path.exists(os.path.join(project_folder, 'visualizations')):
                print(f"   • View visualizations: {os.path.join(project_folder, 'visualizations')}")
            
            if os.path.exists(os.path.join(project_folder, 'exports')):
                print(f"   • Access exports: {os.path.join(project_folder, 'exports')}")
                
        else:
            print(f"\\n❌ Reconstruction failed. Check the logs above for details.")
            return 1
        
        print("="*80)
        return 0
        
    except KeyboardInterrupt:
        print(f"\\n\\n⚠️ Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\\n\\n❌ Pipeline failed with error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)