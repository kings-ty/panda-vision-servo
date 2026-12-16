# panda-vision-servo 개발 계획 v2

Dec 16, 2026 · @leo

## 목적과 범위

기존 레포를 유지한 채 세 Track으로 나눠 진행한다. Track A를 먼저 완성해 취업 포트폴리오로 쓰고, Track B는 PhD 연구의 핵심으로, Track C는 RL 경험을 확보하는 용도로 쓴다.

| Track | 연구 질문 | 용도 | 순서 |
| --- | --- | --- | --- |
| A — CV & Manipulation | Model-based 6D pose가 HSV pixel servo보다 얼마나 정확하고 강건한가 | 산업체 CV·Robotics 지원 | 1 |
| B — Physical property estimation | 외형이 같은 물체의 물리 속성을 상호작용 신호로 추정하고, 그 추정으로 제어를 개선할 수 있는가 | PhD, Embodied AI 지원 | 2 |
| C — RL active exploration | 탐색 행동 선택에서 RL이 heuristic보다 나은가 | Robot Learning 지원 | 3 |

하지 않는 것:

- PPO/SAC로 pick-and-place를 학습해 비교하는 벤치마크
- 방산 응용
- 실제 하드웨어 검증 없는 sim-to-real 또는 real-world 성과 주장
- 연구 질문과 무관한 기술 추가 (FoundationPose와 VLM은 선택 사항)
- 리팩토링 자체를 목적으로 하는 작업

## 코드에서 확인된 사실과 제약

현재 perception은 2D 픽셀 오차뿐이고, Panda는 position servo라서 impedance control을 바로 할 수 없다. 아래는 2026-12-16 기준 main 브랜치를 shallow clone해서 확인한 내용이다. 미확인 항목은 Phase 0에서 확인한다.

| 항목 | 확인 내용 | 계획에 미치는 영향 |
| --- | --- | --- |
| Perception | `detection.py`(39줄)는 ROI 안에서 HSV로 빨간색을 마스킹하고, 가장 큰 contour의 bbox 중심 픽셀 오차와 폭만 반환한다 | 6D pose가 없다. Track A의 baseline으로 그대로 보존한다 |
| 제어 인터페이스 | `sim_node`가 `joint_commands`를 `data.ctrl`에 그대로 쓴다 | 관절 위치 명령만 쓰는 구조다 |
| Actuator | `panda.xml`의 actuator1–7은 `general` + `gainprm`/`biasprm` 조합(PD가 내장된 position servo)이고, 손목 3축은 forcerange ±12다 | torque나 impedance 제어가 불가능하다. 별도 모델이 필요하다 |
| 장면 | `sim_node`가 `mjx_single_cube.xml`을 로드한다. cup, bottle 장면도 따로 있다 | 평가용 장면은 새로 정의한다 |
| 센서 | `mjx_single_cube.xml`과 `scene.xml`에 sensor 정의가 없다 | F/T 센서와 contact 측정을 추가해야 한다 |
| 대상 메시 | 루트에 `object_h150mm_rot_x.stl`이 있고, `reconstruction/align_object.py`가 정렬, 스케일, 관성 계산을 한다 | CAD reference로 쓸 수 있다. 단위, 원점, 대칭성은 미확인 |
| ROS2 노드 | `sim_node` 107줄, `vision_node` 60줄, `servo_node` 155줄(scan → servo → grasp → lift → move → place) | 규모가 작아서 감싸기 쉽다 |
| 테스트 | README에 pytest 실행법이 적혀 있다 | 테스트 파일이 실제로 있는지는 미확인 |
| `legacy/`, `docs/` | README에 언급돼 있다 | 존재 여부와 내용 미확인 |

## 아키텍처

새 코드는 ROS에 의존하지 않는 `panda_core`에 쌓는다. 기존 ROS2 노드는 Track A 통합 단계 전까지 손대지 않는다.

*Diagram: ROS2는 panda\_core를 감싸기만 하고, 실험은 panda\_core에서 돈다 (panda\_core 구조 · ROS2 래퍼 4개, 모듈 4개, 인터페이스 1개)*

CV 쪽(perception)과 로봇학습 쪽(control, envs)은 `PoseEstimate` 하나로만 연결된다. 그래서 두 쪽을 따로 개발하고, source만 바꿔서 통합한다.

### 인터페이스

- `PoseEstimate`: `T_world_obj`(4×4), `confidence`(0–1), `valid`, `source`(`gt` | `gt_noise` | `perception`), `stamp`
- `InteractionTrace`: probe 종류, 고정 주기로 기록한 q, dq, 관절 토크, 손목 F/T, 접촉력, EE pose 시계열
- `PhysEstimate`: 파라미터별 평균과 표준편차(질량부터 시작), 사용한 probe 수
- `pose_source`는 `gt`, `gt_noise`, `perception` 셋 중 하나로 고른다. `gt_noise`의 노이즈 모델은 Track A 평가에서 측정한 실제 오차 분포로 만든다. 모든 결과 파일에는 어떤 source를 썼는지 기록한다.

### 최소 변경 원칙

1. `panda_core`를 새 패키지로 추가한다. 기존 파일은 import 경로 수준까지만 고친다.
2. `detection.py`는 옮기지 않는다. `panda_core.perception.hsv`가 기존 함수를 그대로 감싼다.
3. ROS 통합은 `pose_node`를 새로 추가하는 방식으로 한다. 기존 `vision_node`는 남겨두고 launch 인자로 둘 중 하나를 고른다.
4. 기존 `demo.launch.py`의 동작은 regression test로 고정한다.

### 실험 인프라 (처음부터 최소한으로)

- Config: YAML과 dataclass를 쓴다. 실행할 때마다 최종 config, git commit hash, seed를 저장한다.
- 결과는 `runs/<date>_<name>/` 아래 `config.yaml`, `metrics.json`, `raw.csv`(trial별)로 남긴다.
- 장면 생성기는 seed로 고정한다. 학습이 들어간 결과는 seed 5개 이상으로 보고한다.
- pytest로 다음을 검증한다: 고정 이미지에서의 HSV detection, 시뮬레이션 결정성, 고정 장면에서 pose 오차가 임계값 이내인지, Track B controller sanity check.
- Mac에서는 `panda_core`가 ROS 없이 전부 돌아가야 한다. ROS2는 Docker 안에서 통합 데모를 돌릴 때만 쓴다.

## Phase 0 — 감사 (2–3일)

코드는 수정하지 않고 `docs/AUDIT.md` 하나만 산출한다. 브랜치는 `audit/phase0`를 쓴다.

- [ ] Docker에서 기존 데모를 실행하고, baseline 성공 여부와 소요 시간을 기록한다
- [ ] Topic, message, TF 구조를 정리한다. 카메라 이름, fovy, 해상도도 포함한다
- [ ] `servo_node` state machine의 전이 조건, 성공 판정 방식, IK 사용 여부를 확인한다
- [ ] STL의 단위, 원점, watertight 여부, 대칭성, 크기(대각선 길이)를 확인하고, 장면 안 물체의 질량과 접촉 파라미터도 기록한다
- [ ] Depth 렌더링과 GT pose 추출(body xpos/xquat)이 동작하는지 확인한다
- [ ] Actuator와 gripper 종류, timestep, Mac에서의 시뮬레이션 속도(real-time factor)를 측정한다
- [ ] 기존 테스트, `legacy/`, `docs/`가 실제로 있는지 확인한다
- [ ] Adaptive Impedance coursework 파일을 받았는지 확인한다 (목록은 Track B에 있다)
- [ ] 이 계획과 코드가 어긋나는 부분을 목록으로 정리한다

## Track A — CV & Manipulation

A1\~A4가 취업용 MVP다. 핵심 결과물은 같은 seed 장면에서 HSV pixel servo와 6D pose grasp를 비교한 표 하나다.

1. **A1 RGB-D와 GT**: `panda_core.sim`이 RGB, depth, intrinsics, camera extrinsics, 물체의 GT pose를 반환한다.
   - 완료 기준: 알려진 물체를 depth에서 back-projection한 위치가 GT와 일치한다. 허용 오차는 Phase 0 이후 정한다.
2. **A2 Model-based 6D pose**: 처리 순서는 HSV 마스크 → 물체 점군 → voxel downsample → FPFH + RANSAC → point-to-plane ICP다. STL에서는 표면 샘플 점군을 만든다.
   - Confidence는 ICP fitness와 inlier RMSE로 계산한다. 임계값 아래면 `valid=false`로 처리한다.
   - 대칭 물체는 ADD-S로 평가하고, 모호한 축은 보고서에 명시한다.
   - GT는 평가에만 쓴다. pipeline 입력으로는 절대 쓰지 않는다.
   - 실패하면 다음 대안을 순서대로 검토한다: 여러 초기 자세에서 ICP 돌리기, 테이블 평면 제약 걸기, MuJoCo renderer로 render-and-compare.
3. **A3 평가 harness**: 조건 축은 orientation(학습 때 본 구간과 안 본 구간), depth noise 수준, occlusion 비율, 카메라 거리다.
   - 지표: translation (mm), rotation (deg), ADD/ADD-S, 성공률(ADD-S < 물체 지름의 10%), M2에서의 latency
4. **A4 Pose 기반 grasp**: grasp를 물체 좌표계에서 정의한다. 순서는 pre-grasp → approach → grasp → lift → transport → place다. 기존 state machine 구조를 재사용한다.
   - Grasp 직전에 pose를 한 번 더 추정해서 보정한다. Gripper 폭과 lift 후 물체 높이로 실패를 감지하고, 재추정 후 1회 재시도한다.
   - HSV servo와 같은 seed 장면에서 비교한다. 지표: pick-and-place 성공률, grasp 성공률, placement error, 소요 시간, 충돌 횟수, recovery 성공률.
   - Cartesian 목표를 관절 목표로 바꾸는 IK가 필요하다. 기존 코드에 IK가 있는지는 Phase 0에서 확인한다.
5. **A5 Synthetic data**: domain randomization 항목은 조명, 카메라 pose, 물체 pose, 텍스처, 배경, distractor, occlusion, RGB/depth noise다. 출력은 RGB, depth, mask, bbox, 6D pose, intrinsics/extrinsics다.
   - 누수 방지: split은 장면 seed 단위로 나눈다. Test set에는 학습에 쓰지 않은 텍스처와 배경을 따로 남겨둔다.
6. **A6 Learned segmentation**: yolov8n-seg급 경량 모델을 M2의 MPS로 학습한다. HSV 대비 mask IoU를 비교하고, 그 차이가 pose와 grasp 지표에 어떻게 전파되는지 평가한다.
   - HSV가 실패하는 조건(같은 색 distractor, 조명 변화)을 의도적으로 넣는다.
   - Ultralytics는 AGPL 라이선스라서, 공개 레포에서 써도 되는지 확인한다.

## Track B — Interaction-Based Physical Property Estimation

Torque 모델을 먼저 만들고 검증한 다음, 질량 추정 하나로 전체 파이프라인(probe → estimator → ablation → control)을 끝까지 통과시킨다. 마찰과 compliance는 그다음에 확장한다.

1. **B1 Torque 제어 Panda**: `panda.xml`을 복사해서 `panda_torque.xml`을 만들고, actuator1–7을 `motor`로 바꾼다(ctrl = torque). Gripper는 그대로 두고, 원본 모델은 수정하지 않는다.
   - `panda_core.control`에 gravity와 Coriolis 보상(`qfrc_bias`)을 넣은 task-space impedance(OSC) controller를 구현한다.
   - 완료 기준: 중력 아래에서 자세를 유지하고, step response가 안정적이며, 접촉 중에도 발산하지 않는다. 이 단계가 통과해야 다음으로 간다.
2. **B2 센서**: link7과 hand 사이 site에 force/torque sensor를 단다. 관절 토크는 actuator force에서 읽고, 접촉력은 gripper–물체 쌍에 대해 `mj_contactForce`로 계산한다.
   - F/T 값에는 hand 무게가 포함되므로 bias 보상이 필요하다.
3. **B3 물체 변형**: 같은 메시, 같은 시각 재질을 쓰고 질량만 바꾼다. 마찰과 solref/solimp는 나중에 바꾼다.
   - 파라미터 범위는 train, held-out interpolation, extrapolation으로 미리 나눠둔다.
   - MuJoCo 접촉 파라미터를 실제 재료 강성과 같은 물리량으로 해석하지 않는다.
4. **B4 Scripted probe**: lift(잡고 조금 들어 유지), push(일정 속도로 평면 밀기), press(힘 상한을 둔 수직 누르기). 모든 probe에 힘과 속도 상한을 둔다. 결과는 숨겨진 파라미터 라벨과 함께 `InteractionTrace` 데이터셋으로 저장한다.
5. **B5 Estimator 사다리**: (1) analytic baseline: 준정적 lift에서 F\_z / g − hand 질량 (2) 수작업 feature + MLP (3) temporal encoder(1D CNN 또는 GRU). 출력은 평균과 불확실성(Gaussian NLL head 또는 ensemble)이고, calibration도 확인한다.
   - 깨끗한 정적 lift에서는 analytic 방법만으로 질량이 거의 풀린다. 학습 모델의 가치는 노이즈, 짧거나 동적인 probe, 질량과 마찰이 동시에 미지인 상황, 부분 정보에서 보여야 한다. Analytic과 차이가 없으면 그대로 보고한다.
   - Ablation: vision-only, proprio-only, proprio + F/T, + history 길이, oracle(참 파라미터) 상한. Vision-only는 chance 수준이어야 한다. 그보다 높으면 시각 단서가 새고 있다는 뜻이므로 leakage 점검으로 쓴다.
   - 평가: in-distribution, held-out interpolation, extrapolation. Seed 5개 이상, 평균 ± 표준편차와 신뢰구간으로 보고한다.
6. **B6 적응 제어**: 추정값으로 grip force와 impedance gain을 정한다. 값은 물리적으로 타당한 범위 안으로 제한한다.
   - Fixed impedance, coursework의 adaptive impedance, 추정값 기반 제어를 비교한다.
   - 지표: slip, peak force, tracking error, 성공률, disturbance recovery, 안정성

### Coursework에서 필요한 파일

- Adaptive impedance control law 구현 소스 전체
- 사용한 로봇과 시뮬레이션 모델, 환경 설정 (MATLAB인지 Python인지, 어떤 시뮬레이터인지)
- Adaptation law 유도와 안정성 논증이 담긴 보고서나 노트
- Gain, 파라미터 설정 파일과 테스트·플롯 스크립트
- 짧은 메모: 자유도, 제어 주기, torque 제어를 가정했는지 여부
- 개인 과제물을 재사용해도 되는지 확인 (본인 작업이면 보통 문제없지만 확인해둔다)

## Track C — RL-Based Active Physical Exploration

RL은 가장 강한 heuristic을 이길 때만 채택한다. 못 이기면 "heuristic으로 충분하다"를 결과로 보고한다. Track B5의 estimator가 calibrated uncertainty를 내놓아야 시작할 수 있다.

### 문제 정의

- Episode: 숨겨진 물리 파라미터를 가진 물체 하나와 probe 예산 K회
- State: estimator의 평균과 std, 지금까지 쓴 probe 횟수, 누적 interaction cost. 참 파라미터는 넣지 않는다
- Action: push, lift, press, stop (이후 probe 강도나 방향 같은 파라미터형 변형 추가). Stop하면 추정값으로 설정한 controller로 manipulation을 수행한다
- Reward: manipulation 성공 − stop 시점의 추정 오차 − λ · interaction cost(probe 수, 소요 시간, peak force)

### 비교 대상

| 방법 | 설명 |
| --- | --- |
| Random | probe를 무작위로 고르고 무작위 시점에 stop |
| Fixed sequence | 모든 probe를 한 번씩 실행 |
| Best fixed sequence | 오프라인 탐색으로 찾은 최적 고정 순서 |
| Uncertainty heuristic | 예측 std를 가장 많이 줄이는 probe를 greedy하게 선택하고, std가 임계값 아래면 stop |
| PPO | 이산 action, 작은 MLP, CPU에서 학습 |
| Oracle | 참 파라미터를 아는 controller (상한) |

### 설계 주의점

- Probe 하나가 파라미터 하나만 독립적으로 알려주는 구조라면 greedy heuristic이 거의 최적이다. RL이 끼어들 여지는 probe의 정보량이 숨은 상태에 따라 달라질 때만 생긴다. 예를 들면 물체가 움직여야만 push가 마찰 정보를 주거나, 무거운 물체는 lift 중에 미끄러지는 경우다. 그런 task 변형을 고를 수는 있지만, 고른 이유를 보고서에 밝힌다.
- 속도를 높이려면 B4에서 모은 trace로 probe 결과를 샘플링하는 대리 환경에서 학습할 수 있다. 단, 최종 평가는 반드시 물리 시뮬레이션에서 하고, held-out 파라미터가 대리 환경 데이터에 섞이지 않게 한다.
- Go/no-go 기준은 실험 전에 정해둔다. held-out 파라미터에서 seed 5개 이상으로, 가장 강한 heuristic 대비 미리 정한 margin 이상 나아져야 한다.
- Residual RL은 이 판정이 끝난 뒤에 선택적으로 확장한다.

## 통합

최종 데모는 다음 순서로 돌아간다: Track A의 pose → 접근 → Track C의 policy(또는 heuristic)로 probe 선택 → Track B의 추정 → grip force와 impedance 조정 → pick-and-place. 같은 데모를 `pose_source=gt`와 `perception`으로 각각 돌려서 성능 차이를 보고한다.

## 연산 자원

| 작업 | Mac M2 Pro 16GB | KCL HPC |
| --- | --- | --- |
| MuJoCo 시뮬레이션, 데이터 생성, ICP pose | 가능 (CPU) | 불필요 |
| 경량 segmentation 학습 | 가능 (MPS, 소규모) | 큰 모델이나 sweep할 때만 |
| Temporal estimator 학습 | 가능 | 불필요 |
| PPO (저차원 state, 이산 action) | 가능 | seed를 병렬로 돌릴 때만 |
| FoundationPose (선택) | 불가 (CUDA 필요) | 필요 |
| ONNX latency (선택) | — | Jetson AGX Xavier에서 실측 |

Torque 모델은 timestep을 줄여야 할 수 있고, 그러면 시뮬레이션이 느려진다. Phase 0에서 속도를 실측한 뒤 필요하면 이 표를 다시 고친다. HPC 접근이 없어도 MVP 전부를 Mac에서 재현할 수 있어야 한다.

## 일정과 gate

기간은 풀타임에 가깝게 작업한다고 보고 잡은 추정치다. Gate를 통과하기 전에는 다음 단계로 넘어가지 않는다.

*Diagram: Track A MVP가 G1을 통과하면 지원을 시작하고, B와 C는 순서대로 간다 (로드맵 · 단계 7개, gate 3개, 축척 아님)*

전체는 대략 3–4개월 분량이다. G1 이후의 단계들은 지원 활동과 병행한다.

## MVP와 최종 목표

| 구분 | MVP | 최종 목표 |
| --- | --- | --- |
| 취업 (Track A) | A1–A4, HSV 대비 비교표, GIF | A5–A6, learned segmentation이 downstream에 미치는 영향 |
| PhD (Track B) | 질량 추정, ablation, oracle, held-out 평가 | 마찰과 compliance, B6 적응 제어 |
| Robot Learning (Track C) | Heuristic 비교와 go/no-go 결과 (음수도 결과) | 파라미터형 action, residual RL |

## 리스크

| 리스크 | 대응 |
| --- | --- |
| 근거리 부분 관측에서 FPFH가 실패한다 | 다중 초기화 ICP, 평면 제약, render-and-compare |
| STL 대칭성 때문에 pose가 모호하다 | ADD-S로 평가하고, 모호한 축을 명시한다 |
| Torque 제어가 불안정하다 | B1 완료 기준을 통과하기 전에는 다음으로 가지 않는다 |
| 질량 추정이 analytic으로 너무 쉽게 풀린다 | 노이즈, 동적 probe, 복합 미지수 조건에서의 가치를 보인다 |
| RL이 heuristic을 못 이긴다 | 유효한 결과로 보고한다 |
| Mac에서 ROS2를 쓰기 어렵다 | ROS2는 Docker 통합 데모에서만 쓴다 |
| 범위가 계속 늘어난다 | Gate 없이는 다음 Track을 시작하지 않는다 |

## CLI 운영 규칙

1. 단계마다 브랜치를 따로 둔다 (`audit/phase0`, `track-a/a1-rgbd` 식).
2. 각 단계는 완료 기준과 테스트를 `docs/`에 먼저 쓰고, 승인을 받은 뒤에 구현한다.
3. 원본 `panda.xml`과 `mjx_*.xml`을 포함한 `mujoco_menagerie/` 전체, 기존 노드, `demo.launch.py`는 통합 단계 전까지 수정하지 않는다 (2026-12-16 확장). Regression test는 항상 통과해야 한다.
4. README에 올리는 숫자는 config가 저장된 `runs/` 결과에서만 가져오고, 해당 run 디렉터리를 링크한다.
5. 실패와 한계는 기록한다. 검증하지 않은 내용은 성과로 주장하지 않는다.
6. Dependency를 추가할 때는 이유를 한 줄로 밝힌다.
