# Panda ROS2 Demo Project

## 현재 상황 (Current Status) 📋

### 구현된 기능들
✅ **기본 ROS2 Pick-and-Place**
- `demo_node.py`: 7단계 pick-and-place 시퀀스 (5초 간격)
- `mujoco_node.py`: MuJoCo 시뮬레이션 + ROS2 통신
- `run_demo.py`: 통합 런처

✅ **고급 비전 + GraspNet 데모**  
- `panda_cube_demo_with_graspnet.py`: 독립 실행 파일
- 실시간 object detection + visual servoing
- GraspNet 시각화 (Open3D) - `vis.run()` 적용됨
- Optical flow tracking + motion analysis

### 아직 연결 안된 부분
❌ **ROS2 ↔ GraspNet 통합**
- ROS2 노드들은 단순 pick-and-place만
- GraspNet 기능은 독립 파일에서만 동작
- 실시간 비전 제어가 ROS2에 통합되지 않음

## 파일 구조

### ROS2 노드들
- `mujoco_node.py` - MuJoCo 시뮬레이션 노드
- `demo_node.py` - 기본 pick-and-place 컨트롤러
- `run_demo.py` - 전체 시스템 런처

### 독립 데모
- `panda_cube_demo_with_graspnet.py` - 고급 비전 + GraspNet 기능

## 실행 방법

### 1. 기본 ROS2 Pick-and-Place
```bash
cd panda_ros2_simple
python run_demo.py
```
- 미리 정의된 7단계 시퀀스
- ROS2 토픽 통신
- 5초마다 자동 진행

### 2. 고급 비전 + GraspNet 데모
```bash
cd panda_ros2_simple  
python panda_cube_demo_with_graspnet.py
```
- 실시간 object detection
- Visual servoing control
- GraspNet 3D 시각화 (창이 오래 열려있음)
- Optical flow tracking

### 3. 개별 노드 실행 (디버깅용)
```bash
# 터미널 1: MuJoCo 시뮬레이션
python mujoco_node.py

# 터미널 2: 데모 컨트롤러
python demo_node.py
```

## 향후 작업 (TODO)

🔄 **통합 작업**
- [ ] ROS2 노드에 GraspNet 기능 추가
- [ ] 실시간 비전 제어를 ROS2 토픽으로 구현
- [ ] `graspnet_node.py` 새로 생성하거나
- [ ] `demo_node.py`에 비전 기능 통합

🎯 **기능 개선**
- [ ] 다양한 객체 지원
- [ ] 더 정교한 grasp planning
- [ ] 실제 로봇 하드웨어 연동

## 기술 스택

- **ROS2 Humble** - 로봇 통신
- **MuJoCo** - 물리 시뮬레이션  
- **OpenCV** - 컴퓨터 비전
- **Open3D** - 3D 시각화
- **NumPy** - 수치 계산

## 상태 요약

현재 두 개의 별도 시스템이 존재:
1. **ROS2**: 안정적인 basic pick-and-place ✅
2. **독립 데모**: 고급 비전 + GraspNet ✅

**다음 목표**: 두 시스템을 통합하여 ROS2에서도 고급 비전 기능 사용 🎯