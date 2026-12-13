import cv2
import numpy as np
import sqlite3
import os
import shutil

def blob_to_array(blob, dtype, shape=(-1,)):
    """SQLite BLOB을 NumPy 배열로 변환합니다."""
    return np.frombuffer(blob, dtype=dtype).reshape(shape)

def visualize_features_for_db(db_path, image_dir, output_dir):
    """
    COLMAP 데이터베이스에서 특징점을 읽어와 이미지에 그려서 저장합니다.
    """
    print(f"데이터베이스 '{db_path}'를 열고 특징점 시각화를 시작합니다.")
    
    # 데이터베이스 연결
    try:
        db = sqlite3.connect(db_path)
    except sqlite3.OperationalError:
        print(f"오류: 데이터베이스 파일 '{db_path}'를 찾을 수 없습니다.")
        print("먼저 'run_pipeline.py'의 1단계를 실행하여 특징점을 추출해야 합니다.")
        return

    # 이미지 정보와 키포인트 정보 가져오기
    images = db.execute("SELECT image_id, name FROM images").fetchall()
    keypoints_data = {row[0]: blob_to_array(row[1], np.float32, (-1, 6)) for row in db.execute("SELECT image_id, data FROM keypoints").fetchall()}
    
    db.close()

    if not images:
        print("오류: 데이터베이스에서 이미지 정보를 찾을 수 없습니다.")
        return
        
    # 출력 디렉토리 생성
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    print(f"시각화 결과를 '{output_dir}' 폴더에 저장합니다.")

    # 각 이미지에 대해 특징점 그리기
    for image_id, image_name in images:
        if image_id not in keypoints_data:
            continue

        keypoints = keypoints_data[image_id]
        
        # OpenCV의 KeyPoint 객체 형식으로 변환
        cv_keypoints = [cv2.KeyPoint(x=kp[0], y=kp[1], size=kp[2], angle=kp[3]) for kp in keypoints]
        
        # 원본 이미지 읽기
        image_path = os.path.join(image_dir, image_name)
        if not os.path.exists(image_path):
            print(f"경고: 원본 이미지 '{image_path}'를 찾을 수 없습니다. 건너뜁니다.")
            continue
            
        image = cv2.imread(image_path)
        
        # 이미지에 특징점 그리기
        output_image = cv2.drawKeypoints(image, cv_keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        # 결과 이미지 저장
        output_filename = os.path.join(output_dir, f"features_{image_name}")
        cv2.imwrite(output_filename, output_image)

    print(f"완료: {len(images)}개 이미지의 특징점 시각화 결과를 저장했습니다.")


if __name__ == '__main__':
    # --- 설정 ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # COLMAP 작업 디렉토리 (데이터베이스 파일이 있는 곳)
    project_folder = os.path.join(base_dir, "colmap_workspace")
    db_file = os.path.join(project_folder, "database.db")
    
    # 원본 이미지가 있는 폴더
    image_folder = os.path.join(base_dir, "Kelog")
    
    # 특징점이 그려진 이미지를 저장할 폴더
    output_folder = os.path.join(base_dir, "feature_visualization")

    # --- 실행 ---
    visualize_features_for_db(db_path=db_file, image_dir=image_folder, output_dir=output_folder)
