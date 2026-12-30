# From vision to touch: perception and interaction sensing for a simulated Franka Panda

Technical report, December 2026. Repository: github.com/kings-ty/panda-vision-servo.

**Scope.** Everything here is in simulation: MuJoCo 3.3.6 and the Franka Panda model from mujoco_menagerie. Nothing is claimed about real hardware or sim-to-real transfer. Every number links its run directory (config, commit, raw rows) and its stage document, which records the method in full.

## 1. Question and method

The starting repository grasped a box with a 2D colour-threshold (HSV) pixel servo. Its joints are position-controlled, and it has no 3D perception and no notion of contact ([AUDIT.md](AUDIT.md)). The project asks two questions:

- **Track A, vision.** How much better is model-based 6D pose than the pixel servo? Where does it break?
- **Track B, interaction.** Objects that look the same can differ in mass or friction. Can those be estimated from contact and joint torque, and does using the estimate improve control?

An integrated sorting benchmark (Section 4) then combines both. It is inspired by RoboCup ARM Challenge 2026 (MathWorks; arm.robocup.org). It is our own task, and nothing is copied from the challenge.

**Protocol, for every stage:**
- Completion criteria are written down and approved before any implementation.
- Seeds are split into exploration and tuning sets and an unseen evaluation set. The evaluation is run once, with the setup frozen at a recorded commit.
- A failed gate is recorded. A retry is judged on new seeds.
- Bugs found later are fixed, and the affected claims are corrected in place.

## 2. Track A: vision

**A1, camera model** ([A1.md](track-a/A1.md)). A ROS-free RGB-D hand camera with ground-truth pose.
- Back-projection error has a median of 0.0003 mm and a p95 of 0.0005 mm, over 150 observations ([run](../runs/2026-12-19_a1_backprojection/)).
- The same seed gives bit-identical RGB, depth and ground truth.
- A bug was found and fixed: the first RGB render of a scene used different shadow settings. The existing determinism test could not catch it, so a test for history independence was added.

**A2, 6D pose** ([A2.md](track-a/A2.md)). The estimator registers a box model with a planar prior and stable-facet tilt. A confidence score built from free space and silhouette decides whether an estimate is valid.

| criterion (judgement seeds 3000–3099) | threshold | result |
|---|---|---|
| translation, median | ≤ 5 mm | 1.5 mm |
| rotation, median | ≤ 3° | 0.34° |
| false valid | ≤ 2% | 0.5% |
| latency, median | ≤ 300 ms | 60 ms |

[Run](../runs/2026-12-19_a2_pose_eval_s3000/).
- The planned default, FPFH + RANSAC, reached ADD-S 12.5% on this object. It is kept as a negative result.
- The first attempt failed the gate on translation (7.0 mm) and false valid (5.5%). Retry 1 failed on ADD-S (93.5%), because its threshold rule capped it. Retry 2 changed the rule and passed on new seeds 3000–3099.

**A3, where vision breaks** ([A3.md](track-a/A3.md)). Four axes were stressed one at a time: position, depth noise, occlusion and camera distance. Seeds 4000–4099, 5,700 rows ([run](../runs/2026-12-19_a3_eval_s4000/)).

| axis | first level with grasp < 90% | first level with false valid > 2% |
|---|---|---|
| position | ring 6–9 cm | ring 3–6 cm |
| depth noise | σ 4 mm | σ 1 mm |
| occlusion | 25% | 25% |
| camera distance | 0.26 m | 0.26 m |

On every axis, wrong estimates start to pass as valid before grasp success falls: at 40% occlusion, 12% false valid against 58% grasp success. Every false valid is a slide along the box's long axis. The confidence threshold, tuned on clean scenes, does not hold under change.

**A4, grasp** ([A4.md](track-a/A4.md)). Seeds 5000–5099, 100 trials per method ([run](../runs/2026-12-19_a4_eval_s5000_2/)).

| method | pick-and-place | pre-close collisions | other |
|---|---|---|---|
| pose + perception | 100% [96, 100] | 0% | placement error 6.4 mm median |
| original HSV servo | 0% [0, 4] | 41% | up to 301 N |
| pose + perception, 120 mm offset on the first attempt | 100% | 0% | empty-hand detection then retry: 90% |

## 3. Track B: interaction sensing (B1)

Stage document: [B1.md](track-b/B1.md).

**Mass from joint torque** (seeds 8000–8099; mass uniform on 0.05–1.0 kg). The estimate fits a point weight at the tool point to the external joint torque. Joint-torque noise is σ 0.10 Nm.

| estimator | MAE (g) |
|---|---|
| baseline (always the mean mass) | 257 |
| static hold | **3.4** |
| static hold, with a per-run sensor bias of σ 0.5 Nm | 43.0 |
| static hold with bias, after an empty-hand tare | **6.6** |
| while lifting, lift speed varied, compensated | 9.0 (37.5 before the bug fix in Section 4) |
| while lifting, damping 20% wrong | 103 |

[Static run](../runs/2026-12-25_b1_mass_estimate_s8000/); [moving re-run](../runs/2026-12-30_b1_mass_estimate_s8000_speed/).
**Using the estimate:** setting the grip from the estimate placed every object (100/100), with 38% less grip force than a maximum grip (19.5 N vs 31.4 N). It matched the oracle ([run](../runs/2026-12-26_b1_mass_grasp_s8000/)).

**Friction from a tactile slip probe.** The probe lowers the squeeze until the pad force shows slip, and reads μ̂ = F_t/F_n at onset. Pad-force noise is σ 0.1 N; the probe was frozen after tuning and evaluated on seeds 8020–8039 ([run](../runs/2026-12-28_b1_tactile_eval_s8020/)).
- μ̂ MAE 0.066.
- At μ 0.3–0.5: 55/60 successful grasps, against 37/60 for a grip set from mass alone.
- Placing force 18.1 N, against 31.5 N for a maximum grip. Drops during the probe: 3.3%.
- **Not robust:** on the harder seed set 8000–8019 it fails two of its four criteria ([run](../runs/2026-12-28_b1_tactile_eval_s8000_2/)). One near-zero normal force gave a μ̂ of 46,610. Both results are kept.

**Contact model.** Without noslip, MuJoCo's soft contacts creep: no setting tried gave a Coulomb-like slip onset. With the elliptic cone and noslip, slip begins within 0.1 of μ. Everything after B1 stage 2 uses that model, and this is a simulator choice.

## 4. Integrated benchmark: sorting cans that look alike

Stage documents: [S1](arm/S1.md), [stress test](arm/STRESS_CB.md), [S2](arm/S2.md), [S3](arm/S3.md), [S3b](arm/S3b.md).

The task is to place an empty can (15 g) and a full can (350 g) into bins. The two cans look the same. Finger–can friction μ ranges from 0.2 to 1.0.

**S1** ([run](../runs/2026-12-28_arm_s1_eval_s9100/)). The unchanged A4 grasp sorted 200/200 cans, on easy settings.

**Stress test** ([run](../runs/2026-12-28_arm_stress_cb_s9000/)). The same pipeline sorts the full can 0/20 at μ 0.3, and lying cans 0/20.

**S2, a grip that holds** ([run](../runs/2026-12-29_arm_s2_eval_s9200/)).
- A flat pad on a cylinder is a line contact. MuJoCo reduced it to one arbitrary point per pad. The resulting couple put one pad at 96% of its friction limit while the can was still at rest.
- Multi-point contact (multiccd) and condim 6 fixed it: 599/600 empty and 581/600 full cans sorted.
- Limits: the full can is sorted only 85/100 at μ 0.2, and none of those drops was detected by the controller.

**S3, crush limit.** The empty can counts as crushed if the summed pad force exceeds F_crush, and the robot does not know which can is which. The result is a lift-time trigger from joint torque, with a tare and a fallback grip:

| strategy (F_crush 20 N, seeds 9300–9399) | empty sorted / crushed | full sorted |
|---|---|---|
| weigh, then hold fully closed, escalating on loss | 0.997 / 0.002 | 0.992 |
| planned static weigh | — | 0.793 |
| planned weigh + tactile probe | — | 0.695 |

[Run](../runs/2026-12-30_arm_s3_eval_s9300/).

A can has to be held before it can be weighed, and in this simulator the force a static estimate asks for was not enough to carry it.

**S3b, methods from the literature** (seeds 9500–9599; [run](../runs/2026-12-30_arm_s3_eval3b_s9500/)). Three published methods were re-implemented:
- M1, per-finger slip detection that steps up the grip (Wong & Zhu, Front. Robot. AI 2026);
- M2, adaptive admittance grip control (Pavlic et al., IROS 2026);
- M3, a momentum observer for the lift-time load.

| strategy (F_crush 20 N) | empty sorted / crushed | full sorted, first attempt |
|---|---|---|
| early torque trigger, fully closed (inertia fixed) | 0.995 / 0 | 0.988 |
| M1 slip_step | 0.987 / 0 | 0.940 |
| M2 admittance (paper gains) | 0.995 / 0 | 0.755 (0.877 after retry) |
| M3 momentum observer | 0.993 / 0 | 0.982 |

- **M1 and M2 fail their criteria for the same reason.** The pads' tangential force carries more than the weight: the grasp preload, the palm contact, and the placing contact, which reads as slip.
- **M3 gives no gain over finite differences.** Its error is systematic, not noise. Both estimators dip by the same 12% mid-lift on a held can, which points to the point-weight-at-the-tool-point model.
- **A silent bug.** The mass matrix routine returned zeros under MuJoCo 3.3, so every inertia term in S3 and B1 was 0. A momentum-observer test with a known applied force found it. It was fixed, and B1 was re-run (Section 3).

## 5. A general LLM as the grip-force policy, with no VLA (L1)

Stage document: [L1](track-c/L1.md).

**Question.** Recent preprints use a general LLM directly as a robot policy. Can one choose a safe grip force from touch and joint torque, with no task training and no VLA?
- **Model:** gpt-6.3-astra.
- **Decision:** the robot closes at 15 N, and 1 cm into the lift the LLM gets the sensor readings as text and returns the squeeze for the rest of the carry.
- **Real time:** while it answers, the robot holds still for the measured latency.
- **Not given:** which can it is, masses, μ or thresholds.
- **Why μ 0.2:** a fixed-force sweep on development seeds showed that μ 0.3 needs no sensing (a fixed 20 N sorts everything). At μ 0.2 no fixed force works.

| strategy (μ 0.2, seeds 9600–9699) | empty crushed | full, first attempt |
|---|---|---|
| LLM, load + pads | 14 / 100 | 81 / 100 |
| LLM, pads only | 20 / 100 | 78 / 100 |
| engineered `early_max_tare` | 0 / 100 | 88 / 100 |
| adapted 2026 tactile controllers (`slip_step` / `admit`) | 0 / 0 | 74 / 1 |
| best fixed force (20 N) | 14 / 100 | 6 / 100 |
| LLM answers, robot not pausing (counterfactual) | 8 / 100 | 0 / 100 |

<a href="media/l1_astra_full.mp4"><img src="media/l1_astra_preview.gif" width="240" alt="L1 video preview"></a>

[Video](media/l1_astra_full.mp4), 77 s. It is made from cached answers, so the replay reproduces the run exactly.

**Findings:**
- **The LLM told the cans apart every time, also from touch alone.** On full cans it beat a fixed force and the adapted 2026 tactile controllers.
- **It lost to the engineered rule because of the force values it chose.**
    - On empty cans it chose 17–18.5 N "for a safe transport". In this gripper that command peaks above the 20 N limit, and the empty can is crushed: against `early_max_tare`, 84 vs 98 sorted, paired p = 0.001.
    - On full cans it often chose 40 N rather than fully closed, and lost some.
- **It is usable only if the robot waits.** The median answer took 2.3 s; without the pause (last row), the full can slipped out before the answer arrived.
- **Reading:** a general LLM can do the perception part, telling the objects apart from contact, but not the whole job. It does not know the device's force characteristics, for example how a commanded force maps to peak force. Calibration of the plant and engineered low-level control are still needed.
- **Limits:** one model and one prompt, simulation only. The 2026 controllers are adaptations to this gripper. The cost was 410 calls, $2.55. The runs were interrupted three times by connection errors on the client side, and resumed from the cache.

## 6. Running it over ROS 2 (R1)

Stage document: [R1](ros/R1.md); [run](../runs/2026-12-30_r1_ros_vs_noros/).

**Why it was not ROS at first:** the Mac has no ROS 2, and the original three-node servo did not reproduce over ROS: it agreed with its replay on only 6 of 10 seeded scenes ([A4](track-a/A4.md)).

**What was built:** the can sort runs as two ROS 2 nodes.
- `sim_node` owns MuJoCo, the sensor noise and the evaluation meters.
- `sorter_node` runs the unchanged grasp machine and strategies, reading sensors and sending commands as messages.
- **Lockstep:** the simulation steps only when a command arrives, so message timing cannot change a result.

**Result**, on a Jetson AGX Xavier in a ROS 2 Humble container:
- On 40 cans (μ 0.2, seeds 9600–9609, `early_max_tare` and `fixed_gentle`), the ROS run is **identical** to the run without ROS. Outcome, attempts, peak pad force and time agree on every can.
- A rosbag of one episode holds 15,198 messages. **The cost:** about 4,800 round trips per episode; 333 s against 204 s without ROS, on the same Jetson.
- **Limits:** this is still the simulation over ROS, not a real robot, and it is not real time. The LLM strategy was not run over ROS.

## 7. What this shows, and what it does not

1. **Vision's confidence fails before its accuracy** (A3), which is the case for a contact-based signal.
2. **Kinesthesia (joint torque) gives mass well** once the sensor bias is tared and the arm's dynamics are modelled. The limit is unknown joint friction: a 20% damping error gives 103 g.
3. **Cutaneous touch (pad forces) gives friction, but not robustly.** In the integrated task, separating weight from the other forces in the pad signal mattered more than the control law.
4. **Several fixes were simulator fixes** (creep, line contact). The rolling friction standing in for the pad patch is a modelling choice, not a measured value.
5. **A general LLM can read contact, but cannot yet replace the engineering** (L1).
6. **The pipeline runs over ROS 2 with identical results** (R1), once the simulator steps in lockstep with the controller.

**Not done:** lying cans, real hardware, learned (RL) policies, a VLA comparison, and non-point-mass load models.

**Reproduce.** `pytest` runs 153 tests. Each stage document gives the exact command for its runs.
