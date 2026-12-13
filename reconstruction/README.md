# Enhanced 3D Reconstruction Pipeline

This project implements a robust 3D reconstruction pipeline that integrates **COLMAP** with custom **GPU-accelerated algorithms**. It provides two main execution modes: a standard wrapper around COLMAP and an enhanced version with custom feature processing and hybrid reconstruction capabilities.

## 🛠️ Installation & Requirements

### 1. System Dependencies
*   **COLMAP**: Must be installed and accessible via command line.
    *   Ubuntu: `sudo apt-get install colmap`
    *   Windows/Mac: Download from [COLMAP Website](https://colmap.github.io/)

### 2. Python Dependencies
Install the required Python packages:
```bash
pip install -r requirements.txt
```
*Key libraries: `numpy`, `opencv-python`, `torch`, `kornia` (for GPU features), `scipy`, `matplotlib`.*

### 3. Hardware Optimization Notes
*   **Memory Management**: On systems with limited RAM (e.g., 400MB limit mentioned in docs), memory usage is managed manually by:
    *   Reducing the number of threads (`--threads 1`).
    *   Monitoring usage via `nvidia-smi` and system tools.
    *   Using the **Image Resizing** feature to process smaller inputs.

---

## 🚀 Usage

### 1. Standard Pipeline (`run_pipeline.py`)
This is the recommended entry point for standard 3D reconstruction. It acts as a robust automation wrapper around the official COLMAP CLI.

**Command:**
```bash
python run_pipeline.py <path_to_images_folder>
```

**What it does:**
1.  **Image Resizing (Downscaling)**: Automatically downscales images to 800x600 (with padding) to ensure consistent processing and reduce memory usage on constrained hardware.
2.  **Feature Extraction**: Runs COLMAP's SIFT extractor.
3.  **Feature Matching**: Performs exhaustive matching.
4.  **Sparse Reconstruction**: Generates the camera poses and sparse point cloud.
5.  **Dense Reconstruction**: Computes depth maps and fuses them into a dense point cloud.
6.  **Meshing**: Generates a 3D mesh (`final_mesh.ply`) from the dense cloud.

---

### 2. Enhanced Pipeline (`run_pipeline_ver3.py`)
This version implements advanced algorithms and experimental features. It allows for **Hybrid Reconstruction** (GPU features + COLMAP mapper) and custom Python-based SfM.

**Command:**
```bash
# Run standard COLMAP mode with enhanced logging/vis
python run_pipeline_ver3.py <image_folder> --colmap --clean

# Run Hybrid mode (GPU Features + COLMAP Mapper)
python run_pipeline_ver3.py <image_folder> --hybrid --clean
```

#### 🧠 Algorithms & Features in Ver 3

**1. Hybrid Reconstruction Mode (`--hybrid`)**
*   **Concept**: Combines the speed of Deep Learning with the robustness of COLMAP.
*   **Feature Extraction**: Uses **Kornia (PyTorch)** on GPU to extract SIFT features significantly faster than CPU implementations.
*   **Matching**: Performs GPU-accelerated brute-force matching with Lowe's Ratio Test.
*   **Reconstruction**: Exports these GPU-computed features to a COLMAP database, then uses COLMAP's robust incremental mapper for the final structure.

**2. Enhanced SfM Processor (Custom Python Implementation)**
*   **Feature Processing**:
    *   **Multiscale SIFT**: Detects features at multiple scales for better invariance.
    *   **Adaptive Matching**: Dynamically adjusts matching thresholds based on scene content.
    *   **Geometric Verification**: Uses Fundamental/Essential matrix estimation with RANSAC to filter outlier matches.
*   **Incremental Reconstruction**:
    *   **Initialization**: Selects the best initial image pair based on baseline and match count.
    *   **PnP (Perspective-n-Point)**: Estimates pose of new cameras using 2D-3D correspondences.
    *   **Triangulation**: Computes 3D points from stereo views with angle and depth checks.
*   **Optimization**:
    *   **Bundle Adjustment**: Global optimization of camera poses and 3D points using `scipy.optimize.least_squares` (Levenberg-Marquardt algorithm).
    *   **Reprojection Error Minimization**: Minimizes the difference between projected 3D points and observed 2D keypoints.
*   **Dense Reconstruction**:
    *   **PatchMatch Stereo**: Uses COLMAP's PatchMatch implementation for multi-view stereo depth estimation.
    *   **Stereo Fusion**: Fuses depth maps into a consistent point cloud with geometric consistency checks.
    *   **Poisson Meshing**: Surface reconstruction using Poisson surface reconstruction.

**3. Visualization & Analysis**
*   Generates comprehensive plots:
    *   3D Point Cloud & Camera Trajectory
    *   Feature Match Quality
    *   Reprojection Error Distribution
    *   Reconstruction Statistics (Point density, track lengths)

---

### 3. Mesh Alignment & Processing (`align_object.py`)
After generating the mesh, use this tool to align, scale, and prepare it for simulation (e.g., MuJoCo).

**Command:**
```bash
python align_object.py <path_to_final_mesh.ply> --height 0.15 --rotation x
```

**Features:**
*   **Isolates Object**: Automatically removes noise and keeps the largest object cluster.
*   **Aligns**: Orients the object's principal axes with the world coordinates.
*   **Scales**: Resizes the object to a specific target height (e.g., 0.15m).
*   **Centers**: Places the object's base at the origin (0,0,0).
*   **Inertia**: Calculates mass and inertial properties for physics simulation.
*   **Implicit Decimation**: The conversion to OBJ format for MuJoCo compatibility implicitly optimizes the mesh structure, effectively reducing file size and complexity for simulation (serving as the decimation step).

---

## 📂 Project Structure

*   `run_pipeline.py`: Standard automation script.
*   `run_pipeline_ver3.py`: Advanced pipeline entry point.
*   `enhanced_sfm/`: Core package for Ver 3.
    *   `core/`: Main pipeline logic (`colmap_integration.py`, `sfm_processor.py`).
    *   `algorithms/`: Math & Geometry (`geometry.py`, `optimization.py`).
    *   `utils/`: Helpers (`simple_gpu_features.py`, `io_utils.py`).
    *   `visualization/`: Plotting tools.
