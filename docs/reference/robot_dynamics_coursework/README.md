# Robot Dynamics coursework (reference only)

My KCL Robot Dynamics coursework (March 2026): *Tracking and Interaction Control of a
Compliant, Underactuated, Articulated-Soft Robotic Manipulator*. It is kept here as
reference material for Track B. Nothing in this repository imports it.

| File | Content |
|---|---|
| `Coursework_student.py` | Controller: cascaded "ESP-PID" with gravity compensation, `Jᵀ F` contact feed-forward and phase/contact-scheduled gains |
| `simulator_setup.py` | Drake `MultibodyPlant`: 2-link planar arm with series-elastic joints (k = 30.5, 10.01 N·m/rad) and a sprung, frictional wall |
| `plotting.py` | Result plots |
| `dynamics_report.pdf` | Report (13 pages) |

Facts that matter when reusing it:

- **2 DOF, planar, elastic joints, Drake** (`pydrake`). The kinematics, Jacobian and gravity
  model are closed-form for this 2-link arm.
- **Torque control**: the controller outputs motor torque, clipped to ±200 N·m
  (`TORQUE_LIMIT`). The plant runs at `dt = 0.001` s and the controller is called every
  control step.
- **"Adaptive" means gain scheduling.** Gains switch on elapsed time and on contact state
  (contact lost, high joint speed). There is no parameter adaptation law and no stability
  proof of an adaptive scheme, so it is not adaptive impedance control in the formal sense.
- Phase start times are hard-coded (hold 0–2 s, approach 2–5 s, contact 5–6 s, slide
  6–105 s).

For the Panda (7 DOF, MuJoCo) only the ideas carry over: gravity compensation plus `Jᵀ F`,
contact-state gain scheduling and the high-speed brake. The Panda controller is written
from MuJoCo's own `mj_jac`, `mj_fullM` and `qfrc_bias`.
