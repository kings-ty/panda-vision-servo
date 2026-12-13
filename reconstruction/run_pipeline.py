import os
import subprocess
import shutil
import sys
import importlib
from PIL import Image

# sqlite3 is a standard library, but may be missing from some Python builds.
# In this case, ImportError occurs and we install the alternative library pysqlite3-binary.
try:
    import sqlite3
except ImportError:
    print("Could not find the default 'sqlite3' module. Attempting to install alternative package 'pysqlite3-binary'.")
    try:
        # Install package using pip
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pysqlite3-binary"])
        # Import again after installation
        import sqlite3
        print("Successfully installed and imported 'pysqlite3-binary'.")
    except Exception as e:
        print(f"Error occurred during package installation or import: {e}")
        print("To continue the script, 'sqlite3' or 'pysqlite3-binary' is required.")
        print("Please install manually: pip install pysqlite3-binary")
        exit(1)

class ColmapPipeline:
    def __init__(self, project_path, image_path):
        self.project_path = os.path.abspath(project_path)
        self.image_path = os.path.abspath(image_path)
        self.resized_image_path = os.path.join(self.project_path, "resized_images")
        self.db_path = os.path.join(self.project_path, "database.db")
        self.sparse_path = os.path.join(self.project_path, "sparse")
        self.dense_path = os.path.join(self.project_path, "dense")

        if not shutil.which("colmap"):
            print("Error: 'colmap' executable not found.")
            print("Please install COLMAP and add it to PATH. (e.g., sudo apt-get install colmap)")
            exit()
            
        self._create_directories()
        self._resize_images()

    def _create_directories(self):
        print("Creating working directories...")
        os.makedirs(self.project_path, exist_ok=True)
        os.makedirs(self.resized_image_path, exist_ok=True)
        os.makedirs(self.sparse_path, exist_ok=True)
        os.makedirs(self.dense_path, exist_ok=True)
        print(f"Project path: {self.project_path}")

    def _resize_images(self):
        print("Resizing images to 800x600...")
        image_files = [f for f in sorted(os.listdir(self.image_path)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"Error: No image files found in {self.image_path}.")
            exit(1)
        
        # Use all images (as original)
        print(f"Processing total of {len(image_files)} images.")
            
        for i, image_file in enumerate(image_files):
            print(f"Resizing... {i+1}/{len(image_files)}: {image_file}")
            try:
                original_path = os.path.join(self.image_path, image_file)
                resized_path = os.path.join(self.resized_image_path, image_file)
                
                with Image.open(original_path) as img:
                    # Calculate original aspect ratio
                    original_width, original_height = img.size
                    target_width, target_height = 800, 600
                    
                    # Calculate maximum size while maintaining aspect ratio
                    ratio = min(target_width/original_width, target_height/original_height)
                    new_width = int(original_width * ratio)
                    new_height = int(original_height * ratio)
                    
                    # Resize
                    resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    resized_img.save(resized_path, quality=95)
                    
            except Exception as e:
                print(f"Warning: Failed to resize {image_file}: {e}")
                shutil.copy2(original_path, resized_path)
                
        print(f"Resized {len(image_files)} images to 800x600.")
        self.image_path = self.resized_image_path

    def _run_command(self, stage_name, cmd, attempt=1):
        """Execute given COLMAP command and return success status."""
        print(f"\n===== {stage_name} Starting (attempt: {attempt}) =====")
        print(f"Executing command: {' '.join(cmd)}")
        
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    print(output.strip())
            
            rc = process.poll()
            if rc != 0:
                print(f"Warning: Error occurred in {stage_name} stage (exit code: {rc}).")
                return False
            
            print(f"===== {stage_name} Completed =====")
            return True
        except Exception as e:
            print(f"Error: Exception occurred during {stage_name} execution: {e}")
            return False

    def run_feature_extraction(self):
        """Stage 1: SIFT feature extraction (retry with single thread if fails)"""
        image_files = [f for f in sorted(os.listdir(self.image_path)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        image_list_path = os.path.join(self.project_path, "image_list.txt")
        with open(image_list_path, "w") as f:
            for image_name in image_files:
                f.write(f"{image_name}\n")
        
        # Attempt 1: GPU usage
        cmd = ["colmap", "feature_extractor", "--database_path", self.db_path, "--image_path", self.image_path, "--image_list_path", image_list_path, "--ImageReader.single_camera", "1", "--FeatureExtraction.use_gpu", "1", "--SiftExtraction.max_num_features", "16384", "--FeatureExtraction.num_threads", "2"]
        if self._run_command("Stage 1: Feature Extraction", cmd, attempt=1):
            return True
        
        # Attempt 2: CPU fallback (safer mode)
        print("Retrying with lower specs: falling back to CPU.")
        cmd = ["colmap", "feature_extractor", "--database_path", self.db_path, "--image_path", self.image_path, "--image_list_path", image_list_path, "--ImageReader.single_camera", "1", "--FeatureExtraction.use_gpu", "0", "--SiftExtraction.max_num_features", "16384", "--FeatureExtraction.num_threads", "1"]
        if not self._run_command("Stage 1: Feature Extraction", cmd, attempt=2):
            print("Error: Could not complete Stage 1.")
            return False
        return True

    def run_feature_matching(self):
        """Stage 2: Feature matching (retry with relaxed matching criteria if fails)"""
        # Since SiftGPU is not supported, run with CPU from the beginning.
        # Attempt 1: GPU usage, default Ratio
        cmd = ["colmap", "exhaustive_matcher", "--database_path", self.db_path, "--FeatureMatching.use_gpu", "1"]
        if self._run_command("Stage 2: Feature Matching", cmd, attempt=1):
            # After successful matching, check if actual matching occurred
            db = sqlite3.connect(self.db_path)
            matches_count = db.execute("SELECT count(*) FROM two_view_geometries").fetchone()[0]
            db.close()
            if matches_count > 0:
                print(f"Success: Found matches in {matches_count} image pairs.")
                return True
            else:
                print("Warning: Stage 2 completed without errors, but no matched images found.")

        # Attempt 2: CPU usage, relaxed Ratio criteria  
        print("Retrying with lower specs: using CPU and relaxing matching criteria (Ratio).")
        cmd = ["colmap", "exhaustive_matcher", "--database_path", self.db_path, "--FeatureMatching.use_gpu", "0", "--SiftMatching.max_ratio", "0.9"]
        if not self._run_command("Stage 2: Feature Matching", cmd, attempt=2):
            print("Error: Could not complete Stage 2.")
            return False
        
        # Final check
        db = sqlite3.connect(self.db_path)
        matches_count = db.execute("SELECT count(*) FROM two_view_geometries").fetchone()[0]
        db.close()
        if matches_count == 0:
            print("Error: Despite all attempts, could not find matched images.")
            print("This is likely a problem with the image data itself (insufficient overlap, featureless surfaces, etc.).")
            print("Solutions:")
            print("1. Capture images with more overlapping areas")
            print("2. Capture images from various angles")
            print("3. Capture in environments/objects rich in features")
            return False
            
        print(f"Success: Found matches in {matches_count} image pairs.")
        return True

    def run_sparse_reconstruction(self):
        """Stage 3: Structure from Motion (SfM)"""
        cmd = ["colmap", "mapper", "--database_path", self.db_path, "--image_path", self.image_path, "--output_path", self.sparse_path]
        if not self._run_command("Stage 3: Structure from Motion", cmd):
            print("Error: Could not complete Stage 3.")
            return False
        return True

    def run_dense_reconstruction(self):
        """Stage 4: Dense Reconstruction (retry with reduced memory cache if fails)"""
        # Image undistortion usually doesn't fail
        cmd_undistort = ["colmap", "image_undistorter", "--image_path", self.image_path, "--input_path", os.path.join(self.sparse_path, "0"), "--output_path", self.dense_path, "--output_type", "COLMAP"]
        if not self._run_command("Stage 4a: Image Undistortion", cmd_undistort):
            return False

        # Attempt 1: GPU usage (using correct option --PatchMatchStereo.gpu_index)
        cmd_stereo = ["colmap", "patch_match_stereo", "--workspace_path", self.dense_path, "--PatchMatchStereo.geom_consistency", "true", "--PatchMatchStereo.gpu_index", "0"]
        if not self._run_command("Stage 4b: Dense Matching", cmd_stereo, attempt=1):
            # Attempt 2: CPU fallback
            print("GPU usage failed. Retrying with CPU.")
            cmd_stereo = ["colmap", "patch_match_stereo", "--workspace_path", self.dense_path, "--PatchMatchStereo.geom_consistency", "true"]
            if not self._run_command("Stage 4b: Dense Matching", cmd_stereo, attempt=2):
                print("Error: Could not complete Stage 4b.")
                return False
        
        cmd_fusion = ["colmap", "stereo_fusion", "--workspace_path", self.dense_path, "--output_path", os.path.join(self.dense_path, "fused.ply")]
        if not self._run_command("Stage 4c: Stereo Fusion", cmd_fusion):
            return False
        return True

    def run_mesh_generation(self):
        """Stage 5: Mesh Generation (retry with single thread if fails)"""
        dense_ply = os.path.join(self.dense_path, "fused.ply")
        output_mesh = os.path.join(self.project_path, "final_mesh.ply")
        
        # Attempt 1: 4 threads
        cmd = ["colmap", "poisson_mesher", "--input_path", dense_ply, "--output_path", output_mesh, "--PoissonMeshing.num_threads", "4"]
        if self._run_command("Stage 5: Mesh Generation", cmd, attempt=1):
            return True

        # Attempt 2: Single thread (safer mode)
        print("Retrying with lower specs: limiting CPU threads to 1.")
        cmd = ["colmap", "poisson_mesher", "--input_path", dense_ply, "--output_path", output_mesh, "--PoissonMeshing.num_threads", "1"]
        if not self._run_command("Stage 5: Mesh Generation", cmd, attempt=2):
            print("Error: Could not complete Stage 5.")
            return False
        return True

    def run_pipeline(self):
        """Execute the entire pipeline sequentially and retry on failures."""
        print("Starting 3D reconstruction pipeline (automatic retry feature enabled).")
        
        if not self.run_feature_extraction(): return
        if not self.run_feature_matching(): return
        if not self.run_sparse_reconstruction(): return
        if not self.run_dense_reconstruction(): return
        if not self.run_mesh_generation(): return
        
        print(f"\n===== Pipeline Completed Successfully! =====")
        print(f"Final 3D model saved to: {os.path.join(self.project_path, 'final_mesh.ply')}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_folder = os.path.join(base_dir, "resized_images")
    project_folder = os.path.join(base_dir, "colmap_workspace_resized_images")

    # Before starting the pipeline, delete previous project directory to start fresh
    if os.path.exists(project_folder):
        print(f"Deleting existing project directory '{project_folder}'.")
        shutil.rmtree(project_folder)

    pipeline = ColmapPipeline(project_path=project_folder, image_path=image_folder)
    pipeline.run_pipeline()
