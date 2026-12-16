# Phase 0 — Repository & Feasibility Audit

- 날짜: 2026-12-16
- 범위: 이 저장소 (`kings-ty/panda-vision-servo`, `main` = `ffef409`) + `~/Documents/taeyeonglee*/` (Robot Dynamics coursework, 저장소 밖)
- 실측은 이 저장소로 옮기기 전 로컬 작업본(`~/k25032974_sensing/mujoco_ros2_ws`)에서 했다. 노드 Python 소스·`params.yaml`·모델 XML 4종·STL이 이 저장소와 **바이트 단위로 동일**함을 확인했으므로 (다른 것은 launch 인자 설명 문자열과 README뿐) 결과는 그대로 유효하다.
- 원칙: **코드 수정 없음.** 아래 수치는 별도 scratch venv(MuJoCo 3.3.6, arm64 Python 3.12)에서 기존 코드를 그대로 돌려 측정한 값이다. 표본이 작은 것은 "관찰"로 표시했고 벤치마크로 쓰면 안 된다.
- 반영된 방향 결정: **Phase 4 PPO/SAC 비교 벤치마크 제외 (Gymnasium env만 만듦), Phase 6은 estimator-first (RL은 이후 확장)**, CV 파이프라인과 로봇학습 파이프라인은 `PoseEstimate` 하나의 계약으로 분리.

---

## 1. 현재 구현된 기능과 실제 코드 구조

```
panda-vision-servo/
├── README.md, .gitignore           (*.ply, *.pt, resized_images 제외)
├── docs/                           report PDF, demo 영상/GIF, hand camera 이미지, 이 문서
├── src/panda_vision_servo/         ★ 실제로 동작하는 ROS2 패키지 (ament_python)
│   ├── sim_node.py                 MuJoCo step(10 ms), RGB 30 Hz publish, joint_states, GT object pose
│   ├── vision_node.py              HSV 빨강 검출 → target/error (PointStamped: x,y=px 오차, z=bbox 폭)
│   ├── servo_node.py               state machine (아래)
│   ├── detection.py                ROS 무의존 HSV 검출
│   ├── config/params.yaml, launch/demo.launch.py
│   └── test/test_detection.py      4개 테스트 → 로컬에서 4 passed
├── mujoco_menagerie/franka_emika_panda/   Menagerie에서 이 모델만 vendor (+ hand_cam, 충돌 그룹, 추가 scene)
├── object_h150mm_rot_x.stl         COLMAP → align_object 결과 (시뮬 물체)
├── reconstruction/                 COLMAP 파이프라인 (run_pipeline.py, run_pipeline_ver3.py, enhanced_sfm/, align_object.py)
└── legacy/                         초기 standalone 데모, panda_ros2_simple (/home/ty 하드코딩, 참고용)
```

저장소에 **없는 것**: `final_mesh.ply` (gitignore `*.ply`), COLMAP 입력 사진 (`resized_images/` 제외). 따라서 저장소만으로는 STL 생성 과정을 재현할 수 없다 → 입력 사진은 LFS 또는 외부 링크, `final_mesh.ply`는 LFS로 넣을지 결정 필요 (vertex color가 있어 Phase 3 texture 실험에도 쓸 수 있다).

### ROS2 topic 구조 (`panda_vision_servo`)

| Topic | Type | Pub → Sub | 비고 |
|---|---|---|---|
| `camera/image_raw` | sensor_msgs/Image rgb8 640×480 | sim → vision | frame_id `hand_cam` |
| `target/error` | geometry_msgs/PointStamped | vision → servo | z=0이면 미검출 |
| `target/debug_image` | Image | vision | subscriber 있을 때만 |
| `joint_states` | JointState (7 arm + finger_joint1) | sim → servo | sim time stamp |
| `joint_commands` | Float64MultiArray (8) | servo → sim | **관절 각도 목표** → `data.ctrl` |
| `servo/state` | String | servo | |
| `sim/object_pose` | PoseStamped (world) | sim | GT, controller는 안 씀 (좋음) |

**없는 것:** TF (robot_state_publisher, URDF, camera optical frame 전부 없음), `CameraInfo`, depth, `/clock`. message는 전부 표준 타입, custom msg 없음.

### Grasp state machine (`servo_node.py`)

`PRE_GRASP → SCAN → SERVO → GRASP → LIFT → MOVE → PLACE → RELEASE → RETREAT → DONE` (+ `FAILED`)

- SERVO: J1 ← x 오차, J2·J6 ← y 오차 (pixel 기반 joint-space 비례 제어). **J7(yaw) 제어 없음.**
- 이후 단계는 고정 관절 waypoint로 cosine 보간 (open-loop).
- 성공 조건: **없다.** `DONE`은 "시퀀스를 끝까지 재생했다"는 뜻이다.

### MuJoCo 모델

- `mjx_scene.xml` 기반: timestep 5 ms, implicitfast, iterations 5 (MJX용 설정).
- 액추에이터: arm 7개 = `<position>` (kp 1000/1000/750/750/300/300/300), gripper = `<general>` (gainprm/biasprm). **전부 위치 서보 → 토크 제어 불가.**
- **센서 0개** (`nsensordata = 0`).
- 카메라: `hand_cam` 하나 (hand body, pos 0 0 0.04, hand +z 방향, XML fovy 75, sim_node가 60으로 덮어씀). 손가락이 시야 양옆을 가림 (렌더 확인).
- 물체: freejoint, mass 0.1 kg 수동 지정, inertia 수동 지정 (trimesh 계산값 미사용), friction 1, `solref 0.01 1`.
- `mjx_single_cube.xml`의 메시 경로가 `/home/ty/...` 절대경로로 남아 있다. `sim_node`는 MjSpec으로 우회하지만, XML을 직접 여는 다른 도구(예: `python -m mujoco.viewer`)에서는 깨진다. `legacy/`도 마찬가지 (참고용이므로 수정 대상 아님).

### "GraspNet" 기능의 실체 (포트폴리오 주의)

`legacy/panda_cube_demo_with_graspnet.py`에 GraspNet은 **없다.** (저장소 README는 이미 이 점을 밝히고 있다. `docs/SensingAndPerception.pdf`와 legacy 쪽 README 표현은 아직 확인·정정이 필요하다.)
- `create_synthetic_depth()`: GT object position을 읽어 화면 중앙에 고정 크기 사각형 depth를 그린다.
- `compute_enhanced_grasps()`: 점군 평균 위로 0/45/90/135/180° top-down grasp 5개, quality는 하드코딩.
- 포트폴리오에서 이 단계를 "GraspNet"으로 부르지 않는다. 필요하면 `heuristic_grasp_viz`로 이름을 바꾼다.

## 2. 실측 결과 (scratch venv, 기존 코드 그대로)

### 2.1 물체 / 메시

| 항목 | 값 |
|---|---|
| STL 크기 (x, y, z) | **227 × 52 × 150 mm** (상자형, 이름상 시리얼 박스) |
| faces / verts | 141,291 / 71,988 |
| watertight | **아니오** → volume, 정확한 inertia 계산 불가 |
| MuJoCo 충돌 | 메시의 convex hull 사용 |
| 스케일 근거 | COLMAP 결과가 metric이 아니고 `--height 0.15`로 **가정한 값**. 실측 치수 아님 |
| 정착 후 높이 | body origin z = −2.6 mm (바닥 약간 관통) |

함의:
- Panda gripper 최대 개방 80 mm → **잡을 수 있는 축은 52 mm 면 하나뿐.** 회전된 물체를 잡으려면 J7 yaw 정렬이 필수.
- 색이 균일한 직육면체이므로 서 있는 상태에서 **yaw 180° 대칭** → ADD-S, symmetry-aware rotation error 필수.
- 시뮬 렌더링 메시와 pose 추정의 reference 메시가 **같은 파일**이다. sim 내 pose 정확도는 model mismatch가 0인 낙관적 수치다. → 평가 시 reference를 decimate/노이즈 처리한 버전으로 분리하는 ablation을 넣어야 한다.

### 2.2 Baseline state machine headless 재현 (n=8, 관찰용)

`servo_node` 로직을 상수·타이밍·`detect_red` 그대로 ROS 없이 재현했다.

| 초기 오프셋 (dx, dy, yaw) | state machine 결과 | 실제로 들렸나 (MOVE 종료 시 z) | 최종 |
|---|---|---|---|
| (0, 0, 0) | DONE | 예 (0.50 m) | 놓은 뒤 **옆으로 쓰러짐** (z=0.026 = 두께/2) |
| (0, 0, 0.5 rad) | FAILED | — | 밀려남 |
| (0, 0, 1.57) | FAILED | — | |
| (+3 cm, 0, 0) | DONE | 예 | 서 있음 |
| (−3 cm, 0, 0) | DONE | 예 | 기울어짐 |
| (0, +3 cm, 0) | **DONE** | **아니오** (0.025) | grasp 실패를 모름 |
| (0, −5 cm, 0) | **DONE** | **아니오** | grasp 실패를 모름 |
| (0, +8 cm, 0) | FAILED | — | |

- 8건 중 실제 lift 3건, 똑바로 놓인 것 1건. yaw가 조금만 틀어져도 실패.
- **"DONE ≠ 성공"** 문제가 Phase 2 비교의 전제조건이다. 평가 지표는 GT로 따로 계산해야 한다 (grasp 성공 = lift 중 물체 z 상승, place 성공 = 목표 위치 오차 + upright 여부).

### 2.3 렌더링 / 물리 속도 (M2 Pro, 단일 코어)

| 항목 | 값 |
|---|---|
| model compile | 0.62 s |
| physics | **~9,200 step/s** (5 ms step → 실시간의 ~46배) |
| RGB 렌더 640×480 | **~40 fps** (offscreen, macOS) |
| depth 정확도 (물체 픽셀, mj_ray 대비) | median 0.0 mm, p95 0.2 mm (모서리 outlier 최대 50 mm) |
| segmentation 렌더 | 동작함 (geom id 단위) |

macOS에서 `ARB_clip_control unavailable` 경고가 뜨지만, 0.26 m 거리에서는 depth 정확도에 실질 문제 없음.

### 2.4 로컬 환경

- 시스템 `python3`는 x86_64 build → **MuJoCo import 불가.** conda env `robot`, `ros2_env`(arm64)에는 mujoco/rclpy/torch가 설치돼 있지 않다.
- Mac에 ROS2 없음. COLMAP은 Homebrew로 설치돼 있음.
- Open3D 0.19+ arm64 wheel은 `brew install libusb`가 필요하다 (import 실패 확인).

## 3. 재사용 가능한 모듈

| 모듈 | 재사용 | 비고 |
|---|---|---|
| `detection.py` (HSV) | 그대로 | Phase 1 mask 입력, Phase 3 baseline |
| `servo_node` state machine | 로직 추출 | ROS 의존성 분리 후 `panda_core/control/statemachine.py` |
| `sim_node` MjSpec 경로 패치 | 그대로 | 모델 로더로 일반화 |
| `mjx_single_cube.xml`, `mjx_panda.xml` | 기반 | sensor 추가, torque variant 별도 파일 |
| `object_h150mm_rot_x.stl` | 그대로 | + decimated 버전 (pose reference용) |
| `align_object.py` | 그대로 | 좌표계 정의 문서화 필요 |
| `final_mesh.ply` vertex color | 활용 가능 | 텍스처 있는 물체로 HSV를 어렵게 만드는 Phase 3 실험에 유용 |
| `reconstruction/enhanced_sfm` | 포트폴리오 서술만 | 파이프라인에는 불필요 |
| `legacy/` | 보존만 | 개발 대상 아님 |
| Robot Dynamics coursework | **개념만** | §8 참조 |

## 4. 기존 코드에서 수정해야 하는 부분 (Phase 0 리팩토링 범위)

1. ~~버전 관리, menagerie vendor, legacy 분리~~ → 이 저장소에서 해결됨. 남은 것: vendor한 Menagerie의 upstream commit을 README에 기록, 대용량 바이너리(STL 7 MB, docs 영상) LFS 여부.
2. **경로**: `mjx_single_cube.xml`의 `/home/ty` 절대경로 → XML 기준 상대 경로 (`../../object_h150mm_rot_x.stl`).
3. **ROS 무의존 core 추출** (아래 §11 아키텍처).
4. **센서 추가**: hand site에 `force`/`torque` sensor (wrist F/T), finger pad `touch` sensor, 접촉력은 `mj_contactForce`. joint torque는 `qfrc_actuator`.
5. **Torque 모델 variant**: `mjx_panda_torque.xml` — `<motor>` 액추에이터 (forcerange 87/87/87/87/12/12/12 Nm). gravity·Coriolis 보상은 `qfrc_bias`로 직접. 기존 position 모델은 baseline으로 유지.
6. **성공 판정**: GT 기반 evaluator (state machine의 `DONE`과 분리).
7. **ROS2 쪽 보강** (Docker 통합 데모용): `CameraInfo`, depth `32FC1`, TF (`world → panda_link0 → … → hand → hand_cam → hand_cam_optical`). MuJoCo 카메라는 −z를 바라보고 +y가 위, ROS optical frame은 +z 전방 +y 아래 → `R = diag(1, −1, −1)` 고정 변환.
8. 물체 inertia: 수동값 대신 박스 근사 또는 watertight 처리 후 계산값 사용, 초기 z를 바닥 관통 없게.
9. README / report 표현 정정 ("GraspNet" 등).

## 5. 필요한 신규 모듈 및 dependency

| 용도 | 패키지 | 로컬(M2) |
|---|---|---|
| sim | mujoco 3.3.x | ✅ (arm64 Python 필수) |
| 점군 정합 | open3d (+ `brew install libusb`) | ✅ |
| 메시 | trimesh | ✅ |
| 평가 | scipy, numpy, pandas | ✅ |
| config/seed | hydra-core 또는 단순 YAML + dataclass | ✅ |
| env | gymnasium | ✅ |
| segmentation | ultralytics (yolov8n-seg), torch MPS | ✅ (학습 수 시간 추정) |
| estimator | torch (1D-CNN / GRU / TCN) | ✅ |
| (선택) RL | stable-baselines3 SAC | ✅ |
| (선택) FoundationPose | CUDA, nvdiffrast | ❌ → HPC 전용 |
| (선택) MJX 대량 병렬 | jax[cuda] | ❌ → HPC 전용 |
| 배포 | ROS2 Humble in Docker (arm64 Linux image) | Docker로만 |
| 배포 | onnx, onnxruntime | ✅ / Jetson은 실측 시에만 기록 |

## 6. Phase별 실현 가능성

| Phase | 판단 | 근거 / 주요 리스크 |
|---|---|---|
| 0 | ✅ | 위 리팩토링 + 액추에이터·센서 감사 포함 |
| 1 | ✅ 핵심 | depth 정확·GT 추출 쉬움. **리스크: FPFH가 이 물체에 약함** — 직육면체의 평면은 FPFH descriptor가 거의 같고, 손목 카메라 top-down 근거리 시야에서는 윗면 하나만 보인다. **권장 init: 지지 평면(테이블) prior + mask min-area-rect/PCA + depth → (x, y, yaw) → ICP**, FPFH+RANSAC은 비교 baseline으로. fallback: PPF(Drost) 또는 render-and-compare. 대칭은 ADD-S + yaw mod 180°. |
| 2 | ✅ 핵심 | IK가 필요함 (현재 없음): MuJoCo Jacobian 기반 damped least squares로 충분. HSV servo vs pose grasp가 포트폴리오 하이라이트. 공정 비교를 위해 같은 초기 pose 분포·seed·GT evaluator 사용. |
| 3 | ✅ | segmentation 렌더로 mask/bbox/pose 자동 생성 가능. **주의: 빨간 물체 + 파란 바닥에서 HSV는 이미 완벽**하므로, learned seg의 가치는 texture(PLY vertex color), 빨간 distractor, 조명 변화 조건에서만 나온다. leakage 방지: scene seed 단위 split + 물체 pose/배경 조합을 split별로 분리. |
| 4 | ✂️ 축소 | Gymnasium env와 `pose_source` 스위치만. PPO/SAC/classical 비교 벤치마크는 하지 않는다 (연구 가치 낮음, sparse pick-place는 시간 소모). 필요하면 SAC 하나. |
| 5 | ⚠️ | **torque 모델부터.** joint-space impedance → task-space OSC 순서. 안정성 리스크: 5 ms step + implicitfast에서 고강성 OSC는 진동 가능 → timestep 2 ms 또는 gain 상한 필요. Variable impedance는 passivity/energy tank 또는 K, D 범위 제한으로 안전 제약. |
| 6 | 🎯 연구 핵심 | **estimator-first**: 고정된 probing 동작(누르기·들기·밀기) → F/T + proprioception 시계열 → temporal encoder → (mass, μ, CoM offset, compliance) 추정 → grip force / impedance 조절. RL은 "probing 선택 policy" 또는 residual RL로만 확장. 아래 §6.1 참조. |
| 7 | ✅ | config, seed, 결과 저장 구조를 Phase 0에서 깔아두면 이후 비용 거의 없음. |
| 8 | ✅ | Jetson ONNX는 실측했을 때만 기록. 실제 하드웨어 검증 없이는 sim-to-real 주장 안 함. |

### 6.1 Phase 6 연구 설계 시 주의점 (코드 관점)

- **질량은 sim에서 너무 쉽다.** lift 중 joint torque/F/T z 성분이 mg를 거의 그대로 보여준다. 질량 단독 추정은 "되는 게 당연한" 결과라 ablation의 대비가 약하다.
- **정보량이 흥미로운 변수는 마찰 μ, CoM offset, compliance**다. 특히 "slip 없이 최소 grip force로 들기"처럼 필요한 grip force ∝ mg/μ인 task를 쓰면 "추정이 실제로 조작 성공을 바꾸는가"를 직접 측정할 수 있다 (oracle = 정답 파라미터로 force 설정 → 상한).
- **강성**: MuJoCo `solref/solimp`는 재료 강성과 같은 물리량이 아니다. compliance 실험은 `flexcomp`(MuJoCo 3 deformable) 또는 물체 내부 slide joint + spring으로 만든 "compliant object"로 따로 정의하고, 보고서에 그 정의를 명시한다.
- **hidden variable 유지**: env 내부 `PhysParams`는 estimator 입력 경로에 없어야 한다 (구조적 분리 + 테스트로 검증).
- **held-out**: 파라미터 공간의 격자 중 일부 조합(예: 고질량 × 저마찰 모서리)을 학습에서 완전히 제외 → OOD 평가.
- **노벨티 프레이밍**: interactive perception, RMA(Kumar et al. 2021) 류에서 다뤄진 주제다. "새 발견"이 아니라 **"vision / proprio / force / history 각 modality의 기여도를 통제된 ablation으로 분석"**으로 쓴다. 비교군: vision-only / proprio-only / +F/T / +history / oracle.

## 7. Mac M2 Pro 16GB에서 가능한 범위 (추정치, 측정 아님 표시)

| 작업 | 근거 | 예상 |
|---|---|---|
| pose estimation 평가 1,000 trials | ICP 수십 ms + 렌더 25 ms | 수 분 (측정 예정) |
| synthetic dataset 20k장 RGB-D+mask | 렌더 ~40 fps ×3 pass | ~30분 (추정) |
| yolov8n-seg 학습 (MPS) | 20k장, 50 epoch | 수 시간 (추정) |
| Phase 6 probing 데이터 10k episode | 3 s probe = 600 step, 9.2k step/s | ~10–15분/코어, 병렬 시 수 분 (추정) |
| estimator 학습 (GRU/TCN) | 소형 시계열 | 분 단위 |
| SAC state-based (선택) | 1M step, CPU/MPS | 수 시간–하루 (추정) |

**결론: 모든 핵심 실험(Phase 0–2, 3, 5, 6 estimator)은 로컬에서 재현 가능하게 설계한다.** HPC가 없어도 결과가 재현돼야 한다.

## 8. HPC가 필요한 실험

| 실험 | 필수 여부 | 예상 비용 |
|---|---|---|
| FoundationPose 비교 backend | 선택 | 추론만 하면 H100 수 GPU-hour (추정) |
| MJX 대규모 병렬 RL | 선택 | 수십 GPU-hour (추정) |
| seed 다수 sweep | 선택 (CPU로도 가능, 시간만 더 듦) | |

HPC 접근이 끊겨도 본 결과가 무효가 되지 않도록 HPC 결과는 "추가 비교"로만 둔다.

## 9. Adaptive Impedance Control coursework 재사용성

찾은 위치: `~/Documents/taeyeonglee/` (와 내용이 동일한 사본 `taeyeonglee 2`–`6`, md5 동일)
- `Coursework_student.py` (491줄), `simulator_setup.py`, `plotting.py`, `dynamics_report.pdf`

내용:
- **Drake** 기반 **2-DOF 평면 elastic-joint** manipulator, 벽 접촉 sliding task.
- 제어기: "ESP-PID" cascade (link PD + gravity 보상 + `Jᵀ F_contact` feedforward + spring 관계로 motor torque).
- "adaptive"는 **시간 phase + 접촉 상태에 따른 gain scheduling**이다. 파라미터 추정 법칙(Slotine–Li 등)이나 impedance adaptation law는 없다.
- 해석적 2-DOF FK/IK/Jacobian, phase 시각 하드코딩.

판단: **코드 이식은 불가능에 가깝고, 개념만 재사용한다.** (gravity 보상 + Jᵀ F, 접촉 상태 기반 gain scheduling, 안전 brake 로직). Panda 7-DOF에서는 MuJoCo의 `mj_jac`, `mj_fullM`, `qfrc_bias`로 OSC/impedance를 새로 쓰는 게 빠르다. 진짜 "adaptive impedance"를 비교군으로 넣으려면 접촉력 오차 기반 K/D 적응 법칙(예: force-tracking variable impedance)을 새로 정의해야 한다. coursework 파일을 레포에 넣을지는 선택 사항이다 (참고 자료로 `docs/reference/`에 두는 정도 권장).

## 10. 기술적 위험 요소 및 예상 병목

1. **FPFH on box-like 물체** (§6) → 지지평면 prior init 준비.
2. **sim 메시 = reference 메시** → 낙관적 pose 정확도. decimated/noisy reference로 ablation.
3. **손가락 가림 + 근거리** → 부분 관측. 카메라를 손목 뒤로 빼거나 scan 높이 조정 필요할 수 있음.
4. **gripper 80 mm vs 물체 52 mm** → grasp 여유 28 mm, 위치 오차 허용량이 작다 (pose 정확도의 중요성이 커서 Phase 1–2 비교에는 오히려 좋음).
5. **place 단계에서 물체가 쓰러짐** → 높이 150 mm / 바닥 52 mm의 키 큰 물체. place 높이·속도 조정 필요. 평가 지표에 upright 포함.
6. **torque 제어 안정성** (5 ms step).
7. **Mac 환경**: x86 Python 혼재, Open3D libusb, ROS2 없음 → `panda_core`는 순수 Python + `requirements-mac.txt`, ROS2는 Docker 통합 데모 전용.
8. **macOS offscreen 렌더러**: 멀티프로세스 렌더링 시 컨텍스트 문제 가능 → 데이터 생성은 프로세스별 renderer.
9. **과잉 구현 리스크**: Phase를 한 번에 진행하면 범위가 반년 이상으로 커진다 → Phase마다 완료 기준을 먼저 승인.

## 11. 아키텍처: CV와 로봇학습을 독립 개발 후 통합

```
panda_core/                 ROS 의존성 없음, 순수 Python, Mac에서 전부 실행
  sim/        모델 로더(경로 패치), 렌더러(RGB / depth / seg / intrinsics), GT pose, 센서(F/T, contact), PhysParams(hidden)
  perception/ HSV(기존 detection.py), learned seg, FPFH/RANSAC/ICP, plane-prior init  →  PoseEstimate
  control/    기존 state machine(baseline), IK, pose-based grasp, joint impedance, OSC
  estimation/ probing primitives, temporal encoder (Phase 6)
  envs/       Gymnasium env (pose_source 스위치)
  eval/       GT evaluator, metrics(ADD/ADD-S, success, force), result writer
src/panda_vision_servo/     ROS2 노드 = panda_core를 감싸는 얇은 wrapper (기존 노드는 그대로 동작 유지)
experiments/  configs/*.yaml, seeds, results/<run_id>/{config.yaml, raw.csv, summary.json}
```

**두 파이프라인의 유일한 계약:**

```python
@dataclass(frozen=True)
class PoseEstimate:
    T_world_obj: np.ndarray   # 4x4
    confidence: float         # 0..1
    valid: bool
    t: float                  # sim time
```

- 로봇학습/제어 쪽은 `pose_source ∈ {gt, gt+noise_model, perception}`으로 교체 가능.
- `noise_model`은 **Phase 1 평가에서 나온 실제 오차 분포**(translation/rotation 오차 + 실패율)로 만든다.
- 학습·튜닝은 싼 `gt+noise`로, 최종 평가만 `perception`을 루프에 넣는다 → "GT로 학습"과 "perception으로 평가"가 구조적으로 분리되고, GT leakage 방지를 테스트로 강제할 수 있다 (perception 모듈은 `MjData`의 object qpos에 접근 불가, 렌더 이미지·intrinsics·로봇 상태만 입력).

## 12. Phase별 예상 개발 기간 (풀타임 기준 추정)

| Phase | 기간 |
|---|---|
| 0 리팩토링 + 센서 + GT evaluator | 3–5일 |
| 1 RGB-D + 6D pose + 평가 | 1–1.5주 |
| 2 pose-based grasp + HSV 비교 | 1주 |
| **0→1→2 한 바퀴 (지원용 숫자)** | **2–3주** |
| 3 synthetic data + yolov8n-seg | 1.5–2주 |
| 4 Gymnasium env만 | 3–4일 |
| 5 torque 모델 + impedance/OSC | 2–3주 |
| 6 probing + estimator + ablation | 4–8주 |
| 7 | 각 Phase에 내장, 마무리 1주 |
| 8 Docker/ROS2 통합, README, 영상, report | 1–2주 |

## 13. MVP vs 최종 연구 목표

**MVP (취업 포트폴리오, 2–3주)**
- `panda_core` + GT evaluator + 센서
- RGB-D + plane-prior/ICP 6D pose (+ FPFH 비교), ADD-S·오차·latency·노이즈/가림 강건성 표
- pose-based grasp (J7 yaw 포함) vs 기존 HSV servo: 같은 초기 pose 분포 N≥100, seed 고정, success/placement/time 표
- README에 before/after 숫자

**최종 연구 목표 (PhD SOP)**
- torque 모델 + impedance/OSC
- 동일 외관·다른 물리 파라미터 물체, probing 기반 estimator, modality ablation, oracle 상한, held-out 파라미터 OOD 평가
- 추정 결과로 grip force/impedance 조절 → 조작 성공률·peak force 개선 측정
- (확장) probing 선택 policy 또는 residual RL

## 14. 우선순위

1. Phase 0 (모든 것의 전제, 특히 GT evaluator)
2. Phase 1 → Phase 2 (취업용 숫자, 가장 높은 ROI)
3. Phase 6 연구 질문은 **지금 SOP에 서술**, 구현은 Phase 5 torque 모델 후
4. Phase 5 → Phase 6 estimator
5. Phase 3 (seg 학습은 HSV가 실패하는 조건을 먼저 만든 뒤에만 의미 있음)
6. Phase 4 env (Phase 6 RL 확장이 필요해질 때)
7. Phase 8 마무리, Jetson은 실측 시에만

## 15. 승인 필요 사항

- ~~git 저장소 / menagerie 처리~~ → `kings-ty/panda-vision-servo`로 해결, 작업 브랜치 `audit/phase0`
- `final_mesh.ply`와 COLMAP 입력 사진을 저장소에 넣을지 (LFS) 아니면 외부 보관 + 링크로 둘지
- coursework 파일을 `docs/reference/`로 복사할지 (저장소가 public이므로 과제 코드 공개 가능 여부를 먼저 확인)
- Phase 0 착수 전, Phase 0의 완료 기준(테스트 목록, evaluator 출력 형식)을 먼저 작성해서 승인받는다
