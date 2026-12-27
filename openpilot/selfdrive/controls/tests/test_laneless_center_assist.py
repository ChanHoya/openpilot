from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.drive_helpers import (
  compute_laneless_center_assist,
  read_laneless_center_adjust,
)
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.modeld import get_action_from_model


def _make_lane_lines(y_center: float, width: float = 3.2):
  n = ModelConstants.IDX_N
  half_w = 0.5 * width
  lines = np.zeros((4, n), dtype=float)
  lines[1, :] = y_center - half_w
  lines[2, :] = y_center + half_w
  probs = np.array([0.1, 0.9, 0.9, 0.1], dtype=float)
  return lines, probs


def test_adjust_zero_is_identity():
  v_ego = 20.0
  base_curv = 0.0002
  lines, probs = _make_lane_lines(y_center=0.30)
  assert compute_laneless_center_assist(
    base_curv, v_ego, 0.0,
    lane_lines=lines, lane_line_probs=probs,
  ) == pytest.approx(base_curv)


def test_deadzone_preserves_base_curvature():
  v_ego = 20.0
  base_curv = 0.0001
  # Inside 12cm deadzone: +0.08m and -0.08m
  for y_c in [0.0, 0.05, -0.05, 0.11, -0.11]:
    lines, probs = _make_lane_lines(y_center=y_c)
    assert compute_laneless_center_assist(
      base_curv, v_ego, 10.0,
      lane_lines=lines, lane_line_probs=probs,
    ) == pytest.approx(base_curv)


def test_left_drift_steers_right():
  v_ego = 20.0
  base_curv = 0.0
  # Vehicle biased to the left -> lane center is to the right (+y_center)
  lines, probs = _make_lane_lines(y_center=0.25)
  res = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  # Must command positive curvature (steer right toward center)
  assert res > base_curv


def test_right_drift_steers_left():
  v_ego = 20.0
  base_curv = 0.0
  # Vehicle biased to the right -> lane center is to the left (-y_center)
  lines, probs = _make_lane_lines(y_center=-0.25)
  res = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  # Must command negative curvature (steer left toward center)
  assert res < base_curv


def test_scaling_with_adjust_percent():
  v_ego = 20.0
  base_curv = 0.0
  lines, probs = _make_lane_lines(y_center=0.30)
  curv_10 = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  curv_20 = compute_laneless_center_assist(
    base_curv, v_ego, 20.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  assert curv_10 > base_curv
  assert curv_20 > curv_10


def test_suppressed_on_sharp_curve():
  v_ego = 20.0
  # Sharp curve: curv_mag = 0.005 (radius 200m)
  sharp_curv = 0.005
  lines, probs = _make_lane_lines(y_center=0.30)
  res = compute_laneless_center_assist(
    sharp_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  assert res == pytest.approx(sharp_curv)


def test_suppressed_during_lane_change():
  v_ego = 20.0
  base_curv = 0.0
  lines, probs = _make_lane_lines(y_center=0.30)
  # Active desire
  res_desire = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
    desire=int(log.Desire.laneChangeRight),
  )
  assert res_desire == pytest.approx(base_curv)

  # High lane change probability
  res_prob = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=probs,
    lane_change_prob=0.35,
  )
  assert res_prob == pytest.approx(base_curv)


def test_suppressed_at_low_speed():
  base_curv = 0.0
  lines, probs = _make_lane_lines(y_center=0.30)
  res_slow = compute_laneless_center_assist(
    base_curv, 4.0, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  assert res_slow == pytest.approx(base_curv)


def test_suppressed_on_low_confidence_lanes():
  v_ego = 20.0
  base_curv = 0.0
  lines, _ = _make_lane_lines(y_center=0.30)
  # Low probability lines
  low_probs = np.array([0.05, 0.1, 0.1, 0.05], dtype=float)
  res = compute_laneless_center_assist(
    base_curv, v_ego, 10.0,
    lane_lines=lines, lane_line_probs=low_probs,
  )
  assert res == pytest.approx(base_curv)


def test_read_laneless_center_adjust(tmp_path: Path):
  # Default when None
  assert read_laneless_center_adjust(None) == 10.0

  # Get int from params
  params_int = NS(get_int=lambda k: 15 if k == "LanelessCenterAdjust" else 0)
  assert read_laneless_center_adjust(params_int) == 15.0

  # Fallback to param path file
  (tmp_path / "LanelessCenterAdjust").write_text("20\n", encoding="utf-8")
  params_file = NS(
    get_int=lambda _k: (_ for _ in ()).throw(RuntimeError("no Cython key")),
    get_param_path=lambda: str(tmp_path),
  )
  assert read_laneless_center_adjust(params_file) == 20.0

  # Fallback to default on invalid content
  (tmp_path / "LanelessCenterAdjust").write_text("invalid_val\n", encoding="utf-8")
  assert read_laneless_center_adjust(params_file) == 10.0


def test_modeld_get_action_integration():
  v_ego = 20.0
  prev_action = log.ModelDataV2.Action(
    desiredCurvature=0.0,
    desiredAcceleration=0.0,
    shouldStop=False,
    desiredVelocity=20.0,
  )
  plan = np.zeros((ModelConstants.IDX_N, 15), dtype=np.float32)
  lines, probs = _make_lane_lines(y_center=0.30)
  model_output = {
    'plan': plan.reshape(1, ModelConstants.IDX_N, 15),
    'action': np.zeros((1, 2), dtype=np.float32),
    'lane_lines': lines.reshape(1, 4, ModelConstants.IDX_N, 1),
    'lane_lines_prob': np.repeat(probs.reshape(1, 4), 2, axis=1),
  }

  action_adj_0 = get_action_from_model(
    model_output, prev_action, 0.3, 0.2, v_ego, 0.0, 0.3,
    laneless_center_adjust=0.0,
  )
  action_adj_10 = get_action_from_model(
    model_output, prev_action, 0.3, 0.2, v_ego, 0.0, 0.3,
    laneless_center_adjust=10.0,
  )

  # With 10% laneless center adjust and vehicle to the left (y_center=+0.30),
  # desiredCurvature must be positive to steer right toward center
  assert action_adj_0.desiredCurvature == pytest.approx(0.0)
  assert action_adj_10.desiredCurvature > 0.0


def test_boundary_drift_escalates_recovery_while_mild_drift_unchanged():
  v_ego = 18.0  # ~65 km/h (seg 42 post-lane-change shape)
  lines_mild, probs = _make_lane_lines(y_center=0.30)
  lines_edge, _ = _make_lane_lines(y_center=0.90)

  c_mild = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_mild, lane_line_probs=probs)
  c_edge = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_edge, lane_line_probs=probs)
  assert c_edge > c_mild * 3.0
  assert c_edge <= 0.0028

  # Low-confidence lane lines must not trigger boundary escalation
  low_probs = np.array([0.1, 0.40, 0.40, 0.1], dtype=float)
  c_edge_low_conf = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_edge, lane_line_probs=low_probs)
  assert c_edge_low_conf < c_edge * 0.5


def test_curve_reappearance_never_reverses_curve_sign():
  # 000001ca--3 t=199.5s shape: right curve with sudden lane reappearance strongly left of center
  lines, probs = _make_lane_lines(y_center=-0.97, width=3.16)
  res = compute_laneless_center_assist(0.0015, 13.5, 15.0, lane_lines=lines, lane_line_probs=probs)
  assert res >= 0.0


def test_weak_lane_plan_continuity_clamps_direct_action_spikes():
  from openpilot.selfdrive.controls.lib.drive_helpers import stabilize_low_speed_curvature

  n = ModelConstants.IDX_N
  k_plan = 0.00614
  v_ego = 4.03
  yaws = (k_plan * v_ego * np.asarray(ModelConstants.T_IDXS, dtype=float)).tolist()
  yrates = [k_plan * v_ego] * n
  weak_mv2 = NS(
    orientation=NS(z=yaws),
    orientationRate=NS(z=yrates),
    velocity=NS(x=[v_ego] * n),
    laneLineProbs=[0.01, 0.03, 0.02, 0.01],
    meta=NS(laneChangeState=0, desire=0),
  )
  # 000001c9--16 t=990.22 shape: mK=0.0454 vs pK=0.00614
  clamped = stabilize_low_speed_curvature(v_ego, 0.04541, k_plan, weak_mv2)
  assert abs(clamped - k_plan) < 0.025

  # Higher urban speed (v=7.0 m/s, 25.2 km/h) with weak lanes clamps wild spike
  v_hi = 7.0
  k_hi = -0.00605
  weak_hi = NS(
    orientation=NS(z=(-0.00605 * v_hi * np.asarray(ModelConstants.T_IDXS, dtype=float)).tolist()),
    orientationRate=NS(z=[k_hi * v_hi] * n),
    velocity=NS(x=[v_hi] * n),
    laneLineProbs=[0.05, 0.15, 0.18, 0.05],
    meta=NS(laneChangeState=0, desire=0),
  )
  clamped_hi = stabilize_low_speed_curvature(v_hi, -0.02122, k_hi, weak_hi)
  assert abs(clamped_hi - k_hi) < 0.009

  # Confident lanes above 4.5 m/s must stay exact identity
  conf_hi = NS(
    orientation=NS(z=(-0.00605 * v_hi * np.asarray(ModelConstants.T_IDXS, dtype=float)).tolist()),
    orientationRate=NS(z=[k_hi * v_hi] * n),
    velocity=NS(x=[v_hi] * n),
    laneLineProbs=[0.1, 0.90, 0.90, 0.1],
    meta=NS(laneChangeState=0, desire=0),
  )
  assert stabilize_low_speed_curvature(v_hi, -0.02122, k_hi, conf_hi) == pytest.approx(-0.02122)


def test_modeld_assist_state_slew_limits_lane_reacquisition():
  v_ego = 13.5
  prev_action = log.ModelDataV2.Action(
    desiredCurvature=0.0015, desiredAcceleration=0.0, shouldStop=False, desiredVelocity=v_ego,
  )
  plan = np.zeros((1, ModelConstants.IDX_N, 15), dtype=np.float32)
  lines_far, _ = _make_lane_lines(y_center=0.95)
  weak_probs = np.array([0.05, 0.05, 0.05, 0.05], dtype=float)
  strong_probs = np.array([0.1, 0.92, 0.92, 0.1], dtype=float)
  assist_state = {}

  out_weak = {
    'plan': plan,
    'action': np.zeros((1, 2), dtype=np.float32),
    'lane_lines': lines_far.reshape(1, 4, ModelConstants.IDX_N, 1),
    'lane_lines_prob': np.repeat(weak_probs.reshape(1, 4), 2, axis=1),
  }
  get_action_from_model(
    out_weak, prev_action, 0.3, 0.2, v_ego, 0.0, 0.3,
    laneless_center_adjust=15.0, assist_state=assist_state,
  )
  assert assist_state["delta"] == pytest.approx(0.0)

  out_strong = dict(out_weak, lane_lines_prob=np.repeat(strong_probs.reshape(1, 4), 2, axis=1))
  get_action_from_model(
    out_strong, prev_action, 0.3, 0.2, v_ego, 0.0, 0.3,
    laneless_center_adjust=15.0, assist_state=assist_state,
  )
  assert assist_state["reacq_timer"] > 0.5
  assert abs(assist_state["delta"]) <= max(0.00012, (0.90 / (v_ego ** 2)) * 0.05) + 1e-6


def test_return_velocity_damping_and_post_lc_ramp():
  v_ego = 18.0
  lines_60, probs = _make_lane_lines(y_center=-0.60)
  lines_25, _ = _make_lane_lines(y_center=-0.25)
  lines_80, _ = _make_lane_lines(y_center=-0.80)

  # 1) Returning rapidly toward center (y_center=-0.60, rate=+0.80) reduces correction sharply vs stationary
  c_stat = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_60, lane_line_probs=probs, y_center_rate=0.0)
  c_ret = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_60, lane_line_probs=probs, y_center_rate=0.80)
  assert c_stat < 0.0
  assert abs(c_ret) < abs(c_stat) * 0.45

  # 2) Near center and already moving back across center -> zero correction (prevents overshoot/ping-pong)
  c_cross = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_25, lane_line_probs=probs, y_center_rate=0.90)
  assert c_cross == pytest.approx(0.0)

  # 3) Actively drifting outward near boundary (y_center=-0.80, rate=-0.40) gets ZERO damping (full rescue)
  c_out_stat = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_80, lane_line_probs=probs, y_center_rate=0.0)
  c_out_drift = compute_laneless_center_assist(0.0, v_ego, 15.0, lane_lines=lines_80, lane_line_probs=probs, y_center_rate=-0.40)
  assert c_out_drift == pytest.approx(c_out_stat)

  # 4) Stateful assist_state tracks lc_cooldown after desire=1 clears and ramps recovery smoothly over 1.0s
  state = {}
  c_lc = compute_laneless_center_assist(
    0.0, v_ego, 15.0, lane_lines=lines_60, lane_line_probs=probs, desire=1, assist_state=state,
  )
  assert c_lc == pytest.approx(0.0)
  assert state["lc_cooldown"] == pytest.approx(1.0)

  c_post_0 = compute_laneless_center_assist(
    0.0, v_ego, 15.0, lane_lines=lines_60, lane_line_probs=probs, desire=0, assist_state=state, y_center_rate=0.0,
  )
  assert abs(c_post_0) < abs(c_stat) * 0.50

  # Outward boundary drift bypasses post-LC cooldown attenuation
  c_post_out = compute_laneless_center_assist(
    0.0, v_ego, 15.0, lane_lines=lines_80, lane_line_probs=probs, desire=0, assist_state=state, y_center_rate=-0.30,
  )
  assert c_post_out == pytest.approx(c_out_stat)

  # After 20 ticks (1.0s) lc_cooldown expires and full strength resumes
  for _ in range(20):
    c_post_done = compute_laneless_center_assist(
      0.0, v_ego, 15.0, lane_lines=lines_60, lane_line_probs=probs, desire=0, assist_state=state, y_center_rate=0.0,
    )
  assert state["lc_cooldown"] == pytest.approx(0.0)
  assert c_post_done == pytest.approx(c_stat)
