from __future__ import annotations

from types import SimpleNamespace as NS

from openpilot.selfdrive.carrot.model_health import (
  ModelHealthStore,
  ModelHealthTracker,
  short_checkpoint,
  write_longitudinal_runtime_info,
  write_model_runtime_info,
)


def _fake_model(exec_s: float = 0.032, drop_perc: float = 0.0, curv: float = 0.001, accel: float = 0.2):
  return NS(
    modelExecutionTime=exec_s,
    frameDropPerc=drop_perc,
    action=NS(desiredCurvature=curv, desiredAcceleration=accel),
  )


def _fake_pose(ok: bool = True):
  return NS(inputsOK=ok, sensorsOK=ok, posenetOK=ok)


def test_short_checkpoint_truncates_long_paths():
  ckpt = "22843c35-4236-4971-bc3b-934fb0cddfc2/40960/b387361f-2abe-4fd3-b341-2f920dcd4aea/1"
  assert short_checkpoint(ckpt) == "22843c35…/1"


def test_model_health_tracker_transitions_and_verdicts(tmp_path):
  write_model_runtime_info({
    "model_name": "Scarab",
    "checkpoint": "22843c35-4236-4971-bc3b-934fb0cddfc2/40960/b387361f-2abe-4fd3-b341-2f920dcd4aea/1",
    "backend": "QCOM",
    "camera_size": [1928, 1208],
    "worker_affinity": [7],
    "worker_priority": 54,
    "started_ts": 1000.0,
  }, base_dir=tmp_path)

  store = ModelHealthStore(base_dir=tmp_path)
  tracker = ModelHealthTracker(store=store, window_size=200, min_pass_frames=25)

  initial = tracker.snapshot()
  assert initial["status"] == "WAIT"
  assert initial["runtime"]["model_name"] == "Scarab"

  # Fewer than min_pass_frames -> CHECKING
  for i in range(10):
    snap = tracker.update(
      float(i), _fake_model(exec_s=0.032),
      odom_valid=True, live_pose=_fake_pose(True), pose_valid=True, gear="park", wall_t=1001.0 + i,
    )
  assert snap["status"] == "CHECKING"
  assert snap["frames_parked"] == 10

  # Reach min_pass_frames cleanly -> PASS
  for i in range(10, 30):
    snap = tracker.update(
      float(i), _fake_model(exec_s=0.033),
      odom_valid=True, live_pose=_fake_pose(True), pose_valid=True, gear="drive", wall_t=1001.0 + i,
    )
  assert snap["status"] == "PASS"
  assert snap["over_50ms_count"] == 0
  assert snap["odom_valid_pct"] == 100.0
  assert snap["pose_valid_pct"] == 100.0
  assert snap["action_finite_ok"] is True

  # Persist & reload via store
  store.save_health(snap)
  reloaded = store.load_health()
  assert reloaded["status"] == "PASS"
  assert reloaded["runtime"]["checkpoint_short"] == "22843c35…/1"
  assert reloaded["runtime"]["worker_affinity"] == [7]

  # Single >50ms frame triggers WARN
  warn_snap = tracker.update(
    31.0, _fake_model(exec_s=0.055),
    odom_valid=True, live_pose=_fake_pose(True), pose_valid=True, gear="drive", wall_t=1031.0,
  )
  assert warn_snap["status"] == "WARN"
  assert warn_snap["over_50ms_count"] == 1

  # Non-finite output immediately triggers FAIL
  fail_snap = tracker.update(
    32.0, _fake_model(exec_s=0.032, curv=float("nan")),
    odom_valid=True, live_pose=_fake_pose(True), pose_valid=True, gear="drive", wall_t=1032.0,
  )
  assert fail_snap["status"] == "FAIL"
  assert fail_snap["action_finite_ok"] is False
  assert fail_snap["non_finite_count"] == 1


def test_store_overlays_newer_runtime_info(tmp_path):
  store = ModelHealthStore(base_dir=tmp_path)
  tracker = ModelHealthTracker(store=store, min_pass_frames=5)
  for i in range(5):
    snap = tracker.update(float(i), _fake_model(), odom_valid=True, pose_valid=True, wall_t=500.0 + i)
  store.save_health(snap)

  write_model_runtime_info({
    "model_name": "Scarab",
    "checkpoint": "new-ckpt/1",
    "backend": "QCOM",
    "started_ts": 900.0,
  }, base_dir=tmp_path)
  loaded = store.load_health()
  assert loaded["runtime"]["model_name"] == "Scarab"
  assert loaded["runtime"]["checkpoint"] == "new-ckpt/1"

  write_longitudinal_runtime_info({
    "longitudinal_mode": 1,
    "longitudinal_mode_label": "OP 1.0 순정(하이브리드)",
    "planner": "StockLongitudinalPlanner",
  }, base_dir=tmp_path)
  loaded_long = store.load_health()
  assert loaded_long["runtime"]["longitudinal_mode"] == 1
  assert loaded_long["runtime"]["longitudinal_mode_label"] == "OP 1.0 순정(하이브리드)"


def test_startup_calibration_warmup_invalid_frames_do_not_false_fail(tmp_path):
  store = ModelHealthStore(base_dir=tmp_path)
  tracker = ModelHealthTracker(store=store, min_pass_frames=100)

  # 4 initial calibration-warmup frames with finite outputs (matching G80 seg0)
  for i in range(4):
    snap = tracker.update(
      float(i),
      _fake_model(exec_s=0.035),
      model_valid=False,
      odom_valid=False,
      live_pose=_fake_pose(False),
      pose_valid=True,
      gear="park",
      wall_t=1000.0 + i,
    )
  assert snap["non_finite_count"] == 0
  assert snap["warmup_invalid_count"] == 4

  for i in range(4, 204):
    snap = tracker.update(
      float(i),
      _fake_model(exec_s=0.035),
      model_valid=True,
      odom_valid=True,
      live_pose=_fake_pose(True),
      pose_valid=True,
      gear="drive",
      wall_t=1000.0 + i,
    )
  assert snap["status"] == "PASS"
  assert snap["non_finite_count"] == 0
  assert snap["action_finite_ok"] is True
  assert snap["warmup_invalid_count"] == 4
  assert snap["model_valid_pct"] == 100.0

  # Genuine NaN even during warmup must still trigger FAIL
  nan_tracker = ModelHealthTracker(store=store, min_pass_frames=100)
  nan_snap = nan_tracker.update(
    0.0,
    _fake_model(exec_s=0.035, accel=float("nan")),
    model_valid=False,
    odom_valid=False,
    pose_valid=True,
    gear="park",
    wall_t=2000.0,
  )
  assert nan_snap["non_finite_count"] == 1
  assert nan_snap["action_finite_ok"] is False
  assert nan_snap["status"] == "FAIL"


def test_sustained_model_invalid_after_warmup_triggers_fail(tmp_path):
  store = ModelHealthStore(base_dir=tmp_path)
  tracker = ModelHealthTracker(store=store, min_pass_frames=100)

  for i in range(100):
    snap = tracker.update(
      float(i),
      _fake_model(exec_s=0.035),
      model_valid=False,
      odom_valid=True,
      live_pose=_fake_pose(True),
      pose_valid=True,
      gear="drive",
      wall_t=3000.0 + i,
    )
  assert snap["status"] == "FAIL"
  assert snap["non_finite_count"] == 0
  assert snap["model_valid_pct"] == 0.0
  assert "모델 유효율" in snap["summary_ko"]


def test_startup_gpu_warmup_spike_does_not_false_warn(tmp_path):
  store = ModelHealthStore(base_dir=tmp_path)
  tracker = ModelHealthTracker(store=store, min_pass_frames=100)

  # Frame 1 simulates a 769.4 ms QCOM OpenCL/GPU cold-start JIT spike; should not trigger WARN.
  tracker.update(
    0.0,
    _fake_model(exec_s=0.7694),
    model_valid=True,
    odom_valid=True,
    live_pose=_fake_pose(True),
    pose_valid=True,
    gear="park",
    wall_t=4000.0,
  )
  for i in range(1, 120):
    snap = tracker.update(
      float(i),
      _fake_model(exec_s=0.024),
      model_valid=True,
      odom_valid=True,
      live_pose=_fake_pose(True),
      pose_valid=True,
      gear="drive",
      wall_t=4000.0 + i,
    )
  assert snap["status"] == "PASS"
  assert snap["over_50ms_count"] == 0
  assert snap["warmup_over_50ms_count"] == 1
  assert snap["exec_ms_max"] < 50.0

  # An overrun after startup warmup must still trigger WARN normally.
  warn_snap = tracker.update(
    121.0,
    _fake_model(exec_s=0.055),
    model_valid=True,
    odom_valid=True,
    live_pose=_fake_pose(True),
    pose_valid=True,
    gear="drive",
    wall_t=4121.0,
  )
  assert warn_snap["status"] == "WARN"
  assert warn_snap["over_50ms_count"] == 1
