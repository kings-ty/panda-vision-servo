import cv2
import numpy as np
import sqlite3
import os
import shutil

def blob_to_array(blob, dtype, shape=(-1,)):
    """Convert an SQLite BLOB to a NumPy array."""
    return np.frombuffer(blob, dtype=dtype).reshape(shape)

def visualize_features_for_db(db_path, image_dir, output_dir):
    """
    Read keypoints from the COLMAP database, draw them on the images and save them.
    """
    print(f"Opening database '{db_path}' and visualising keypoints.")
    
    # connect to the database
    try:
        db = sqlite3.connect(db_path)
    except sqlite3.OperationalError:
        print(f"Error: database file '{db_path}' not found.")
        print("Run step 1 of 'run_pipeline.py' first to extract keypoints.")
        return

    # fetch image and keypoint information
    images = db.execute("SELECT image_id, name FROM images").fetchall()
    keypoints_data = {row[0]: blob_to_array(row[1], np.float32, (-1, 6)) for row in db.execute("SELECT image_id, data FROM keypoints").fetchall()}
    
    db.close()

    if not images:
        print("Error: no image information found in the database.")
        return
        
    # create the output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    print(f"Saving visualisations to '{output_dir}'.")

    # draw keypoints for each image
    for image_id, image_name in images:
        if image_id not in keypoints_data:
            continue

        keypoints = keypoints_data[image_id]
        
        # convert to OpenCV KeyPoint objects
        cv_keypoints = [cv2.KeyPoint(x=kp[0], y=kp[1], size=kp[2], angle=kp[3]) for kp in keypoints]
        
        # read the original image
        image_path = os.path.join(image_dir, image_name)
        if not os.path.exists(image_path):
            print(f"Warning: original image '{image_path}' not found. Skipping.")
            continue
            
        image = cv2.imread(image_path)
        
        # draw keypoints on the image
        output_image = cv2.drawKeypoints(image, cv_keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        # save the result image
        output_filename = os.path.join(output_dir, f"features_{image_name}")
        cv2.imwrite(output_filename, output_image)

    print(f"Done: saved keypoint visualisations for {len(images)} images.")


if __name__ == '__main__':
    # --- settings ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # COLMAP working directory (where the database file is)
    project_folder = os.path.join(base_dir, "colmap_workspace")
    db_file = os.path.join(project_folder, "database.db")
    
    # folder with the original images
    image_folder = os.path.join(base_dir, "Kelog")
    
    # folder to save images with keypoints drawn
    output_folder = os.path.join(base_dir, "feature_visualization")

    # --- run ---
    visualize_features_for_db(db_path=db_file, image_dir=image_folder, output_dir=output_folder)
