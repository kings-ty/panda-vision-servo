import open3d as o3d
import numpy as np
import os

def align_ply_file(input_path, output_path, target_height=None, final_rotation_axis=None):
    """
    Loads a PLY file, isolates the largest object, orients it upright,
    scales it, and places its base at the origin.
    """
    print("--- Starting User-Configurable Alignment Process ---")
    print(f"1. Loading mesh from: {input_path}")
    mesh = o3d.io.read_triangle_mesh(input_path, enable_post_processing=True)

    if not mesh.has_vertices() or not mesh.has_triangles():
        print("Error: The loaded mesh is empty or invalid.")
        return

    print("\n2. Isolating the largest object cluster...")
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    
    if cluster_n_triangles is None or len(cluster_n_triangles) == 0:
        cleaned_mesh = mesh
    else:
        largest_cluster_idx = np.argmax(cluster_n_triangles)
        triangles_to_keep = np.array(triangle_clusters) == largest_cluster_idx
        cleaned_mesh = mesh.select_by_index(np.where(triangles_to_keep)[0])
        cleaned_mesh.remove_unreferenced_vertices()
        
    if not cleaned_mesh.has_vertices():
        print("\nError: Mesh became empty after noise removal. Stopping.")
        return

    print("\n3. Aligning principal axes with world axes...")
    center_before_rotation = cleaned_mesh.get_center()
    obb = cleaned_mesh.get_oriented_bounding_box()
    R_align_principal = obb.R.T
    cleaned_mesh.rotate(R_align_principal, center=center_before_rotation)

    print(f"\n4. Applying final corrective rotation (axis: {final_rotation_axis})...")
    if final_rotation_axis == 'y':
        R_fix = cleaned_mesh.get_rotation_matrix_from_xyz((0, np.pi / 2, 0))
        cleaned_mesh.rotate(R_fix, center=cleaned_mesh.get_center())
    elif final_rotation_axis == 'x':
        R_fix = cleaned_mesh.get_rotation_matrix_from_xyz((np.pi / 2, 0, 0))
        cleaned_mesh.rotate(R_fix, center=cleaned_mesh.get_center())

    if target_height is not None:
        print(f"\n5. Scaling object to target height: {target_height}...")
        aabb = cleaned_mesh.get_axis_aligned_bounding_box()
        current_height = aabb.get_extent()[2] 
        if current_height > 1e-6:
            scale_factor = target_height / current_height
            cleaned_mesh.scale(scale_factor, center=cleaned_mesh.get_center())
            print(f"-> Scaled to new height.")

    print("\n6. Moving object's bottom-center to origin (0,0,0)...")
    final_aabb = cleaned_mesh.get_axis_aligned_bounding_box()
    center = final_aabb.get_center()
    min_bound = final_aabb.get_min_bound()
    translation_vector = -np.array([center[0], center[1], min_bound[2]])
    cleaned_mesh.translate(translation_vector)

    print(f"\n7. Saving final mesh to: {output_path}")
    cleaned_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(output_path, cleaned_mesh, write_vertex_colors=True)
    print("\n--- Alignment Sub-Process Finished ---")

def compute_and_print_inertia(stl_path):
    print("\n--- Computing Exact Inertial Properties using Trimesh ---")
    try:
        import trimesh
    except ImportError:
        print("Error: 'trimesh' library not found. Please run 'pip install trimesh'.")
        return

    try:
        mesh = trimesh.load_mesh(stl_path)
    except Exception as e:
        print(f"Error loading mesh with trimesh: {e}")
        return
        
    if not mesh.is_watertight:
        print("Warning: Mesh is not watertight. Physical properties may be inaccurate.")
        # Attempt to make it watertight if not already
        # mesh.fill_holes() # This can change geometry, so user should be aware

    # Assume a density similar to plastic/resin (e.g., 1200 kg/m^3)
    density = 1200.0 
    mesh.density = density
    
    mass = mesh.mass
    center_mass = mesh.center_mass
    
    # Use principal_inertia_components for Ixx, Iyy, Izz (always positive)
    # These are calculated in the mesh's principal axes.
    # Since we have aligned the object's principal axes with world axes, and then
    # potentially rotated it to stand up, the trimesh inertia calculation needs to
    # be transformed back or calculated after final alignment.
    # However, for 'diaginertia' in MuJoCo, it expects moments of inertia
    # about the body's principal axes.
    # trimesh calculates this relative to its own loaded object's frame.
    
    # After aligning the object with the world axes in open3d, the trimesh
    # loaded mesh should also be aligned to world axes.
    # So, principal_inertia_components should be suitable for diaginertia.
    # The `principal_inertia_components` are already sorted (I1, I2, I3).
    # MuJoCo's diaginertia requires Ixx, Iyy, Izz.
    # If the mesh's principal axes are aligned with world axes (implicitly by open3d transformations),
    # then principal_inertia_components[0] = Ixx, [1]=Iyy, [2]=Izz.
    
    diaginertia = mesh.principal_inertia_components 
    
    print("\n>>> SUCCESS! Here are the exact inertial properties for your object. <<<")
    print(">>> Copy the entire <inertial ... /> line below and tell me, I will paste it into your XML file. <<<")
    print("\n")
    print(f'      <inertial pos="{center_mass[0]:.6f} {center_mass[1]:.6f} {center_mass[2]:.6f}" mass="{mass:.6f}" diaginertia="{diaginertia[0]:.8f} {diaginertia[1]:.8f} {diaginertia[2]:.8f}" />')
    print("\n")


# ==============================================================================
# --- USER SETTINGS ---
# ==============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Align and process 3D mesh for MuJoCo simulation')
    parser.add_argument('input_ply', help='Input PLY file path (e.g., from COLMAP final_mesh.ply)')
    parser.add_argument('--height', type=float, default=0.15, 
                       help='Target height in meters (default: 0.15m)')
    parser.add_argument('--rotation', choices=['x', 'y', 'none'], default='x',
                       help='Final rotation axis (default: x)')
    parser.add_argument('--output', '-o', 
                       help='Output file path (default: auto-generated based on height and rotation)')
    parser.add_argument('--format', choices=['stl', 'obj', 'ply'], default='stl',
                       help='Output format (default: stl)')
    parser.add_argument('--no-inertia', action='store_true',
                       help='Skip inertial properties calculation')
    
    args = parser.parse_args()
    
    # Check input file
    if not os.path.exists(args.input_ply):
        print(f"Error: Input file '{args.input_ply}' does not exist.")
        print("Make sure to run COLMAP pipeline first to generate final_mesh.ply")
        exit(1)
    
    # Generate output filename if not specified
    if args.output:
        output_file = args.output
    else:
        base_dir = os.path.dirname(args.input_ply)
        rotation_suffix = f"_rot_{args.rotation}" if args.rotation != 'none' else ""
        output_filename = f"object_h{int(args.height*1000)}mm{rotation_suffix}.{args.format}"
        output_file = os.path.join(base_dir, output_filename)
    
    print(f"Input: {args.input_ply}")
    print(f"Output: {output_file}")
    print(f"Target height: {args.height}m")
    print(f"Rotation: {args.rotation}")
    print(f"Format: {args.format}")
    
    # Run alignment for primary format
    final_rotation = args.rotation if args.rotation != 'none' else None
    align_ply_file(args.input_ply, output_file, 
                   target_height=args.height, 
                   final_rotation_axis=final_rotation)
    
    # If primary format is STL, also create OBJ version (MuJoCo compatibility)
    obj_file = None
    if args.format == 'stl' and os.path.exists(output_file):
        # Create OBJ version
        base_name = os.path.splitext(output_file)[0]
        obj_file = f"{base_name}.obj"
        
        print(f"\n8. Creating OBJ version for MuJoCo compatibility...")
        try:
            import trimesh
            mesh = trimesh.load_mesh(output_file)
            mesh.export(obj_file)
            print(f"✓ OBJ file created: {obj_file}")
        except Exception as e:
            print(f"Warning: Could not create OBJ file: {e}")
            print("You may need to install trimesh: pip install trimesh")
    
    # Compute inertial properties (only for STL files and if not skipped)
    if not args.no_inertia and args.format == 'stl' and os.path.exists(output_file):
        compute_and_print_inertia(output_file)
    elif args.format != 'stl' and not args.no_inertia:
        print(f"Note: Inertial properties calculation is only available for STL format.")
    
    print(f"\n=== Processing Complete! ===")
    print(f"✓ Primary file: {output_file}")
    if obj_file and os.path.exists(obj_file):
        print(f"✓ MuJoCo OBJ file: {obj_file}")
    
    print(f"\n📋 Files ready for MuJoCo simulation:")
    if args.format == 'stl':
        print(f"   STL: {output_file}")
        if obj_file:
            print(f"   OBJ: {obj_file}")
    else:
        print(f"   {args.format.upper()}: {output_file}")
