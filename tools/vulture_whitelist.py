"""Reviewed false positives for vulture (docs/MAINTENANCE.md, rule C2). Each entry names why it stays.
Add an entry only with a reason; remove it when the code goes."""
# ruff: noqa
_ = object()

# Called by name: SimServer.handle dispatches getattr(self, "op_" + op) (panda_core/eval/split.py).
_.op_start, _.op_select, _.op_estimate, _.op_tick, _.op_read, _.op_finish
# Looked up by name from scripts/arm_s2_eval.py (GRIPS = (..., "STRONG_PLAIN", ...)).
STRONG_PLAIN
# Provenance of the vendored sampler code (panda_core/learning/oi).
SOURCE_COMMIT
# Dataclass fields: written to CSV/JSON rows, read by name outside Python.
n_samples, z_mm, tilt_err_deg
# Interface signatures: the controller calls grip(ctl, g_planned); hooks get (model, data); launch files are
# loaded by ROS 2 by function name; a pytest autouse fixture is never named.
g_planned, m_, generate_launch_description, _script_module
# MuJoCo spec / camera / ROS message fields: set for the library, never read back in Python.
_.file, _.explicitinertial, _.ipos, _.offheight, _.offwidth, _.azimuth, _.elevation, _.frame_id, _.velocity
# Stored for inspection or restore (kept small on purpose).
_.val_w, _._b1_orig
# reconstruction/: the COLMAP/CUDA pipeline cannot be run in this environment, so locals and public viewer
# methods are left as written; only code with no reference at all was removed (docs/MAINTENANCE.md, log).
_.bundle_adjustment, _.next_track_id, _.optimize, _.launch
bars6, centroids, colmap_success, indices_sorted, kp_idx_prev, responses, MATPLOTLIB_AVAILABLE
