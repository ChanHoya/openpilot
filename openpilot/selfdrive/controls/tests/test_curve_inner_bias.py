import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib.drive_helpers import (
  compute_curve_entry_smooth_factor,
  compute_curve_inner_curvature_assist,
  read_curve_inner_bias,
)
from openpilot.selfdrive.controls.lib.lane_planner_2 import LanePlanner
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan


def _make_trajectory(k_now: float, k_preview: float, v_ego: float):
  t_idxs = np.asarray(ModelConstants.T_IDXS, dtype=float)
  blend = np.clip((t_idxs - 0.35) / 0.35, 0.0, 1.0)
  k_profile = k_now + (k_preview - k_now) * blend
  yaw_rates = k_profile * v_ego
  yaws = np.zeros_like(t_idxs)
  for i in range(1, len(t_idxs)):
    dt = t_idxs[i] - t_idxs[i - 1]
    yaws[i] = yaws[i - 1] + 0.5 * (yaw_rates[i - 1] + yaw_rates[i]) * dt
  return yaws, yaw_rates, t_idxs


def _make_lane_lines(y_center: float, width: float = 3.2):
  n = ModelConstants.IDX_N
  half_w = 0.5 * width
  lines = np.zeros((4, n), dtype=float)
  lines[1, :] = y_center - half_w
  lines[2, :] = y_center + half_w
  probs = np.array([0.1, 0.9, 0.9, 0.1], dtype=float)
  return lines, probs


def test_bias_zero_is_identity():
  v_ego = 18.0
  yaws, yaw_rates, t_idxs = _make_trajectory(0.004, 0.012, v_ego)
  lines, probs = _make_lane_lines(y_center=0.35)
  assert compute_curve_entry_smooth_factor(yaws, yaw_rates, t_idxs, v_ego, 0.3, 0.0) == 1.0
  assert compute_curve_inner_curvature_assist(
    0.004, yaws, yaw_rates, t_idxs, v_ego, 0.3, 0.0,
    lane_lines=lines, lane_line_probs=probs,
  ) == pytest.approx(0.004)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sharp_curve_entry_guides_inner_and_prevents_outer_drift(sign):
  v_ego = 16.0
  base_curv = sign * 0.004
  preview_curv = sign * 0.011
  yaws, yaw_rates, t_idxs = _make_trajectory(base_curv, preview_curv, v_ego)

  centered_lines, probs = _make_lane_lines(y_center=0.0)
  # Drifted toward outside of curve (left in right curve => +y_center; right in left curve => -y_center)
  outer_lines, _ = _make_lane_lines(y_center=sign * 0.30)

  curv_30 = compute_curve_inner_curvature_assist(
    base_curv, yaws, yaw_rates, t_idxs, v_ego, 0.3, 30.0,
    lane_lines=centered_lines, lane_line_probs=probs,
  )
  curv_80 = compute_curve_inner_curvature_assist(
    base_curv, yaws, yaw_rates, t_idxs, v_ego, 0.3, 80.0,
    lane_lines=centered_lines, lane_line_probs=probs,
  )
  curv_outer = compute_curve_inner_curvature_assist(
    base_curv, yaws, yaw_rates, t_idxs, v_ego, 0.3, 30.0,
    lane_lines=outer_lines, lane_line_probs=probs,
  )

  # Must pull strictly further into the curve than base_curv, scaling smoothly with strength
  assert sign * (curv_30 - base_curv) > 0.0
  assert sign * (curv_80 - curv_30) > 0.0
  # Drifting toward the outside must trigger stronger inner recovery than when centered
  assert sign * (curv_outer - curv_30) > 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_inner_overshoot_is_damped_at_apex_exit(sign):
  v_ego = 16.0
  base_curv = sign * 0.010
  # Apex/exit: preview curvature already easing compared to current curvature
  preview_curv = sign * 0.008
  yaws, yaw_rates, t_idxs = _make_trajectory(base_curv, preview_curv, v_ego)

  # Already cut well past target inner offset toward the inner lane line
  too_inside_lines, probs = _make_lane_lines(y_center=-sign * 0.40)
  curv_damped = compute_curve_inner_curvature_assist(
    base_curv, yaws, yaw_rates, t_idxs, v_ego, 0.3, 50.0,
    lane_lines=too_inside_lines, lane_line_probs=probs,
  )
  # Should gently ease curvature (less magnitude toward inside) rather than pushing harder
  assert sign * (curv_damped - base_curv) < 0.0


def test_suppressed_on_straight_low_speed_and_lane_change():
  v_ego = 18.0
  yaws_s, rates_s, t_idxs = _make_trajectory(0.0002, 0.0003, v_ego)
  lines_offset, probs = _make_lane_lines(y_center=0.25)
  assert compute_curve_inner_curvature_assist(
    0.0002, yaws_s, rates_s, t_idxs, v_ego, 0.3, 50.0,
    lane_lines=lines_offset, lane_line_probs=probs,
  ) == pytest.approx(0.0002)

  yaws_c, rates_c, t_idxs = _make_trajectory(0.005, 0.012, v_ego)
  assert compute_curve_inner_curvature_assist(
    0.005, yaws_c, rates_c, t_idxs, 4.0, 0.3, 50.0,
    lane_lines=lines_offset, lane_line_probs=probs,
  ) == pytest.approx(0.005)
  assert compute_curve_inner_curvature_assist(
    0.005, yaws_c, rates_c, t_idxs, v_ego, 0.3, 50.0,
    lane_lines=lines_offset, lane_line_probs=probs, desire=1,
  ) == pytest.approx(0.005)
  assert compute_curve_inner_curvature_assist(
    0.005, yaws_c, rates_c, t_idxs, v_ego, 0.3, 50.0,
    lane_lines=lines_offset, lane_line_probs=probs, lane_change_prob=0.5,
  ) == pytest.approx(0.005)


def test_entry_smooth_factor_reduces_lag_on_entry_only():
  v_ego = 18.0
  yaws_in, rates_in, t_idxs = _make_trajectory(0.003, 0.011, v_ego)
  f30 = compute_curve_entry_smooth_factor(yaws_in, rates_in, t_idxs, v_ego, 0.3, 30.0)
  f80 = compute_curve_entry_smooth_factor(yaws_in, rates_in, t_idxs, v_ego, 0.3, 80.0)
  assert 0.85 <= f80 < f30 < 1.0

  yaws_out, rates_out, _ = _make_trajectory(0.011, 0.005, v_ego)
  assert compute_curve_entry_smooth_factor(yaws_out, rates_out, t_idxs, v_ego, 0.3, 80.0) == 1.0


def test_read_curve_inner_bias_fallback_and_clamping(tmp_path):
  class UnknownKey(Exception):
    pass

  (tmp_path / "CurveInnerBias").write_text("45\n", encoding="utf-8")

  unrebuilt = NS(
    get_int=lambda k: (_ for _ in ()).throw(UnknownKey(k)),
    get_param_path=lambda: str(tmp_path),
  )
  assert read_curve_inner_bias(unrebuilt) == 45.0

  clamped_hi = NS(get_int=lambda k: 180)
  clamped_lo = NS(get_int=lambda k: -20)
  assert read_curve_inner_bias(clamped_hi) == 100.0
  assert read_curve_inner_bias(clamped_lo) == 0.0

  missing = NS(get_int=lambda k: (_ for _ in ()).throw(UnknownKey(k)))
  assert read_curve_inner_bias(missing) == 10.0


def test_s_curve_inflection_suppresses_bias():
  v_ego = 16.0
  # S-curve: currently in left turn (-0.005), previewing right turn (+0.008)
  yaws_s, rates_s, t_idxs = _make_trajectory(-0.005, 0.008, v_ego)
  lines, probs = _make_lane_lines(y_center=0.0)
  curv_s = compute_curve_inner_curvature_assist(
    -0.005, yaws_s, rates_s, t_idxs, v_ego, 0.3, 30.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  # At S-curve inflection, assist should be zero/suppressed, returning base
  assert curv_s == pytest.approx(-0.005)


def test_high_speed_damping_reduces_inner_bias():
  base_curv = 0.004
  prev_curv = 0.010
  # Low-mid speed (50 km/h) vs high speed (90 km/h)
  v_low = 14.0
  v_hi = 25.0
  yaws_low, rates_low, t_idxs = _make_trajectory(base_curv, prev_curv, v_low)
  yaws_hi, rates_hi, _ = _make_trajectory(base_curv, prev_curv, v_hi)
  lines_drift, probs = _make_lane_lines(y_center=0.20)

  curv_low = compute_curve_inner_curvature_assist(
    base_curv, yaws_low, rates_low, t_idxs, v_low, 0.3, 30.0,
    lane_lines=lines_drift, lane_line_probs=probs,
  )
  curv_hi = compute_curve_inner_curvature_assist(
    base_curv, yaws_hi, rates_hi, t_idxs, v_hi, 0.3, 30.0,
    lane_lines=lines_drift, lane_line_probs=probs,
  )
  delta_low = curv_low - base_curv
  delta_hi = curv_hi - base_curv
  assert delta_low > 0.0
  assert delta_hi > 0.0
  assert delta_hi < delta_low


def test_lane_planner_curve_inner_bias_direction_and_responsiveness():
  def run_steps(bias_val: int, curve_speed: float, steps: int = 8) -> float:
    lp = LanePlanner()
    lp.params = NS(get_int=lambda k: bias_val if k == "CurveInnerBias" else 0, get_float=lambda k: 0.0)
    lp.lll_y = np.full(ModelConstants.IDX_N, -1.6)
    lp.rll_y = np.full(ModelConstants.IDX_N, 1.6)
    lp.lll_prob = 0.9
    lp.rll_prob = 0.9
    lp.lll_std = 0.05
    lp.rll_std = 0.05
    lp.lane_width_left = 3.2
    lp.lane_width_right = 3.2
    lp.lanefull_mode = False
    path_t = np.asarray(ModelConstants.T_IDXS, dtype=float)
    out = None
    for _ in range(steps):
      path_xyz = np.zeros((ModelConstants.IDX_N, 3), dtype=float)
      path_xyz[:, 0] = ModelConstants.X_IDXS
      out, _ = lp.get_d_path(NS(), 16.0, path_t, path_xyz, curve_speed)
    return float(out[0, 1])

  assert run_steps(0, 60.0) == pytest.approx(0.0)
  assert run_steps(50, 200.0) == pytest.approx(0.0)
  right_y = run_steps(50, 60.0)
  left_y = run_steps(50, -60.0)
  assert right_y > 0.04
  assert left_y < -0.04
  assert math.isclose(right_y, -left_y, rel_tol=1e-6)


def test_modeld_action_and_smoothing_respect_curve_inner_bias():
  modeld_path = Path(__file__).parents[2] / "modeld/modeld.py"
  helpers_path = Path(__file__).parents[1] / "lib/drive_helpers.py"
  ns = {
    "os": __import__("os"),
    "math": math,
    "np": np,
    "ModelConstants": ModelConstants,
    "Plan": Plan,
    "log": NS(ModelDataV2=NS(Action=NS)),
    "DT_MDL": 0.05,
    "LONG_SMOOTH_SECONDS": 0.3,
    "MIN_LAT_CONTROL_SPEED": 0.3,
    "MIN_SPEED": 1.0,
  }
  needed = {
    "CURVE_INNER_BIAS_KEY", "CURVE_INNER_BIAS_DEFAULT",
    "get_accel_from_plan", "smooth_value", "curv_from_psis", "get_curvature_from_plan",
    "read_curve_inner_bias", "_preview_curvature_from_plan", "_near_lane_y", "_lane_center_and_width",
    "compute_curve_entry_smooth_factor", "compute_curve_inner_curvature_assist",
    "get_lat_smooth_seconds_dynamic", "get_action_from_model",
  }
  for src in (helpers_path, modeld_path):
    tree = ast.parse(src.read_text(encoding="utf-8"))
    body = [
      node for node in tree.body
      if (isinstance(node, ast.FunctionDef) and node.name in needed) or
      (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in needed for t in node.targets))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)

  v_ego = 16.0
  yaws, yaw_rates, _ = _make_trajectory(0.004, 0.012, v_ego)
  plan = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH))
  plan[0, :, Plan.VELOCITY][:, 0] = v_ego
  plan[0, :, Plan.T_FROM_CURRENT_EULER][:, 2] = yaws
  plan[0, :, Plan.ORIENTATION_RATE][:, 2] = yaw_rates
  plan_stds = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH, 2))
  plan_stds[0, 10, Plan.POSITION, 1] = 0.25

  lane_lines = np.zeros((1, 4, ModelConstants.IDX_N, 2), dtype=float)
  lane_lines[0, 1, :, 0] = -1.35
  lane_lines[0, 2, :, 0] = 1.85
  lane_probs = np.zeros((1, 8), dtype=float)
  lane_probs[0, 1::2] = [0.1, 0.9, 0.9, 0.1]

  output = {
    "plan": plan,
    "plan_stds": plan_stds,
    "lane_lines": lane_lines,
    "lane_lines_prob": lane_probs,
  }
  prev = NS(desiredCurvature=0.004, desiredAcceleration=0.0, desiredVelocity=v_ego)

  s0, _, _ = ns["get_lat_smooth_seconds_dynamic"](output, 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=0.0)
  s30, _, _ = ns["get_lat_smooth_seconds_dynamic"](output, 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=30.0)
  s80, _, _ = ns["get_lat_smooth_seconds_dynamic"](output, 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=80.0)
  assert s80 < s30 < s0

  a0 = ns["get_action_from_model"](output, prev, 0.3, 0.4, v_ego, s0, 0.05, curve_inner_bias=0.0)
  a30 = ns["get_action_from_model"](output, prev, 0.3, 0.4, v_ego, s30, 0.05, curve_inner_bias=30.0)
  a80 = ns["get_action_from_model"](output, prev, 0.3, 0.4, v_ego, s80, 0.05, curve_inner_bias=80.0)
  assert a80.desiredCurvature > a30.desiredCurvature > a0.desiredCurvature


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_tight_curve_inside_line_crossing_triggers_strong_outward_recovery_without_sign_flip(sign):
  v_ego = 10.3
  base_curv = sign * 0.0176
  preview_curv = sign * 0.0195
  yaws, yaw_rates, t_idxs = _make_trajectory(base_curv, preview_curv, v_ego)
  # Seg 19 shape: drifted onto/over inside line (e.g. R=+0.45, L=-3.05 => y_center=-1.30)
  lines, probs = _make_lane_lines(y_center=-sign * 1.30, width=3.50)

  curv = compute_curve_inner_curvature_assist(
    base_curv, yaws, yaw_rates, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  # Strongly eases curvature outward (> 0.005 reduction) without ever flipping curve sign
  assert sign * (curv - base_curv) < -0.005
  assert sign * curv > 0.008


def test_high_curvature_tapers_inward_entry_bias():
  v_ego = 13.0
  lines_center, probs = _make_lane_lines(y_center=0.0)

  yaws_mod, rates_mod, t_idxs = _make_trajectory(0.004, 0.007, v_ego)
  curv_mod = compute_curve_inner_curvature_assist(
    0.004, yaws_mod, rates_mod, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines_center, lane_line_probs=probs,
  )

  yaws_tight, rates_tight, _ = _make_trajectory(0.018, 0.021, v_ego)
  curv_tight = compute_curve_inner_curvature_assist(
    0.018, yaws_tight, rates_tight, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines_center, lane_line_probs=probs,
  )

  delta_mod = curv_mod - 0.004
  delta_tight = curv_tight - 0.018
  assert delta_mod > 0.0
  assert delta_tight >= 0.0
  assert delta_tight < delta_mod * 0.4


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_mid_curve_safe_clearance_bounds_counter_steering_dips(sign):
  # Seg 14 shape: G80 comfortably inside curve (R=+1.31m, y_center=-0.38m) while curve continues ahead
  v_ego = 10.0
  base_14 = sign * 0.0084
  yaws_14, rates_14, t_idxs = _make_trajectory(base_14, sign * 0.0110, v_ego)
  lines_14, probs_14 = _make_lane_lines(y_center=-sign * 0.38, width=3.40)
  curv_14 = compute_curve_inner_curvature_assist(
    base_14, yaws_14, rates_14, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines_14, lane_line_probs=probs_14,
  )
  assert abs(curv_14 - base_14) <= 0.18 * abs(base_14)

  # Seg 44 shape: tight curve easing slightly toward inner side (R=+0.80m, y_center=-0.75m)
  base_44 = sign * 0.0190
  yaws_44, rates_44, _ = _make_trajectory(base_44, sign * 0.0185, 10.7)
  lines_44, probs_44 = _make_lane_lines(y_center=-sign * 0.75, width=3.10)
  curv_44 = compute_curve_inner_curvature_assist(
    base_44, yaws_44, rates_44, t_idxs, 10.7, 0.3, 10.0,
    lane_lines=lines_44, lane_line_probs=probs_44,
  )
  assert abs(curv_44 - base_44) <= 0.25 * abs(base_44)
  assert sign * curv_44 > 0.014


def test_modeld_asymmetric_in_curve_unwind_smoothing():
  src = Path(__file__).resolve().parents[2] / "modeld" / "modeld.py"
  tree = ast.parse(src.read_text(), filename=str(src))
  needed = {"get_lat_smooth_seconds_dynamic"}
  ns = {
    "np": np,
    "Plan": Plan,
    "ModelConstants": ModelConstants,
    "get_curvature_from_plan": lambda yaws, rates, t_idxs, v_ego, action_t: 0.0,
    "compute_curve_entry_smooth_factor": lambda *_a, **_kw: 1.0,
  }
  body = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name in needed
  ]
  exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)

  def _make_out(k_action: float, v_ego: float):
    plan = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH))
    plan[0, :, Plan.VELOCITY][:, 0] = v_ego
    plan_stds = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH))
    action = np.array([[k_action * (v_ego ** 2), 0.0]], dtype=float)
    return {"plan": plan, "plan_stds": plan_stds, "action": action}

  v_ego = 11.0
  # Sudden unwind drop inside curve (0.014 -> 0.008): increases smoothing tau above base 0.13s
  s_unwind, _, _ = ns["get_lat_smooth_seconds_dynamic"](
    _make_out(0.008, v_ego), 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=0.0, prev_desired_curvature=0.014
  )
  assert s_unwind > 0.13

  # Entry increase (0.004 -> 0.012): does not inflate smoothing tau
  s_entry, _, _ = ns["get_lat_smooth_seconds_dynamic"](
    _make_out(0.012, v_ego), 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=0.0, prev_desired_curvature=0.004
  )
  assert s_entry <= 0.13

  # S-curve sign reversal (0.008 -> -0.004): does not inflate smoothing tau
  s_rev, _, _ = ns["get_lat_smooth_seconds_dynamic"](
    _make_out(-0.004, v_ego), 0.13, v_ego=v_ego, lat_action_t=0.3, curve_inner_bias=0.0, prev_desired_curvature=0.008
  )
  assert s_rev == pytest.approx(0.13)


def test_entry_smooth_factor_default_bias_10_reduces_entry_lag():
  yaws_in, rates_in, t_idxs = _make_trajectory(0.003, 0.011, 18.0)
  f10 = compute_curve_entry_smooth_factor(yaws_in, rates_in, t_idxs, 18.0, 0.3, 10.0)
  f30 = compute_curve_entry_smooth_factor(yaws_in, rates_in, t_idxs, 18.0, 0.3, 30.0)
  f80 = compute_curve_entry_smooth_factor(yaws_in, rates_in, t_idxs, 18.0, 0.3, 80.0)
  assert 0.85 <= f80 < f30 < f10 < 0.94

  yaws_s6, rates_s6, t_idxs_s6 = _make_trajectory(-0.030, -0.044, 7.5)
  f10_s6 = compute_curve_entry_smooth_factor(yaws_s6, rates_s6, t_idxs_s6, 7.5, 0.3, 10.0)
  f30_s6 = compute_curve_entry_smooth_factor(yaws_s6, rates_s6, t_idxs_s6, 7.5, 0.3, 30.0)
  f80_s6 = compute_curve_entry_smooth_factor(yaws_s6, rates_s6, t_idxs_s6, 7.5, 0.3, 80.0)
  assert 0.85 <= f80_s6 < f30_s6 < f10_s6 < 0.96


def test_default_bias_10_meaningful_entry_lead_and_outer_drift_recovery():
  v_ego = 18.0
  base_curv = 0.004
  preview_curv = 0.009
  yaws, rates, t_idxs = _make_trajectory(base_curv, preview_curv, v_ego)
  centered_lines, probs = _make_lane_lines(y_center=0.0)
  outer_lines, _ = _make_lane_lines(y_center=0.32)

  c_center = compute_curve_inner_curvature_assist(
    base_curv, yaws, rates, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=centered_lines, lane_line_probs=probs,
  )
  c_outer = compute_curve_inner_curvature_assist(
    base_curv, yaws, rates, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=outer_lines, lane_line_probs=probs,
  )
  assert (c_center - base_curv) >= 0.0005
  assert (c_outer - base_curv) > (c_center - base_curv)


def test_lane_center_continuous_across_035_boundary_and_assist_fade():
  from openpilot.selfdrive.controls.lib.drive_helpers import _lane_center_and_width

  n = ModelConstants.IDX_N
  lines = np.zeros((4, n), dtype=float)
  # Asymmetric lane lines (left=-2.00, right=+0.82 => width=2.82, both_center=-0.59, left_single=-0.40, right_single=-0.78)
  lines[1, :] = -2.00
  lines[2, :] = 0.82

  # Step gently across the old 0.35 hard binary cutoff — no discontinuous jump!
  prev_yc = None
  for p_l in (0.38, 0.36, 0.34, 0.32):
    res = _lane_center_and_width(lines, np.array([0.0, p_l, 0.45, 0.0]))
    assert res is not None
    yc, _, _ = res
    if prev_yc is not None:
      assert abs(yc - prev_yc) < 0.05
    prev_yc = yc

  # Both <= 0.25 still returns None
  assert _lane_center_and_width(lines, np.array([0.0, 0.25, 0.20, 0.0])) is None

  # Verify assist_state low-pass fade-out when lane disappears (via AST import of get_action_from_model)
  modeld_path = Path(__file__).parents[2] / "modeld/modeld.py"
  helpers_path = Path(__file__).parents[1] / "lib/drive_helpers.py"
  ns = {
    "os": __import__("os"), "math": math, "np": np,
    "ModelConstants": ModelConstants, "Plan": Plan,
    "log": NS(ModelDataV2=NS(Action=NS)),
    "DT_MDL": 0.05, "LONG_SMOOTH_SECONDS": 0.3,
    "MIN_LAT_CONTROL_SPEED": 0.3, "MIN_SPEED": 1.0,
  }
  needed = {
    "CURVE_INNER_BIAS_KEY", "CURVE_INNER_BIAS_DEFAULT",
    "get_accel_from_plan", "smooth_value", "curv_from_psis", "get_curvature_from_plan",
    "read_curve_inner_bias", "_preview_curvature_from_plan", "_near_lane_y", "_lane_center_and_width",
    "compute_curve_entry_smooth_factor", "compute_curve_inner_curvature_assist",
    "get_lat_smooth_seconds_dynamic", "get_action_from_model",
  }
  for src in (helpers_path, modeld_path):
    tree = ast.parse(src.read_text(encoding="utf-8"))
    body = [
      node for node in tree.body
      if (isinstance(node, ast.FunctionDef) and node.name in needed) or
      (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in needed for t in node.targets))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)

  v_ego = 16.0
  yaws, yaw_rates, _ = _make_trajectory(0.005, 0.011, v_ego)
  plan = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH))
  plan[0, :, Plan.VELOCITY][:, 0] = v_ego
  plan[0, :, Plan.T_FROM_CURRENT_EULER][:, 2] = yaws
  plan[0, :, Plan.ORIENTATION_RATE][:, 2] = yaw_rates
  lane_lines = np.zeros((1, 4, ModelConstants.IDX_N, 2), dtype=float)
  lane_lines[0, 1, :, 0] = -1.30
  lane_lines[0, 2, :, 0] = 1.90
  probs_on = np.zeros((1, 8), dtype=float)
  probs_on[0, 1::2] = [0.0, 0.9, 0.9, 0.0]
  probs_off = np.zeros((1, 8), dtype=float)

  assist_state = {"delta": 0.0}
  prev = NS(desiredCurvature=0.005, desiredAcceleration=0.0, desiredVelocity=v_ego)
  out_on = {"plan": plan, "lane_lines": lane_lines, "lane_lines_prob": probs_on}
  out_off = {"plan": plan, "lane_lines": lane_lines, "lane_lines_prob": probs_off}
  for _ in range(15):
    ns["get_action_from_model"](out_on, prev, 0.3, 0.4, v_ego, 0.0, 0.05, curve_inner_bias=20.0, assist_state=assist_state)
  peak_delta = assist_state["delta"]
  assert peak_delta > 0.0005
  # On lane dropout, assist delta decays smoothly instead of vanishing in 1 frame
  ns["get_action_from_model"](out_off, prev, 0.3, 0.4, v_ego, 0.0, 0.05, curve_inner_bias=20.0, assist_state=assist_state)
  assert 0.5 * peak_delta < assist_state["delta"] < peak_delta


def test_seg15_sustained_right_curve_inner_line_relief():
  # Seg 15 shape: sustained right-hand curve (R=+0.93m, L=-2.45m, width=3.38m, y_center=-0.76m)
  v_ego = 11.4
  base = 0.015
  yaws, rates, t_idxs = _make_trajectory(base, 0.0145, v_ego)
  n = ModelConstants.IDX_N
  lines = np.zeros((4, n), dtype=float)
  lines[1, :] = -2.45
  lines[2, :] = 0.93
  probs = np.array([0.0, 0.9, 0.9, 0.0])
  curv = compute_curve_inner_curvature_assist(
    base, yaws, rates, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  assert curv < base
  assert abs(curv - base) <= 0.25 * abs(base)


def test_seg21_outer_lane_dropout_does_not_unwind_mid_corner():
  from openpilot.selfdrive.controls.lib.drive_helpers import _lane_center_and_width

  n = ModelConstants.IDX_N
  lines = np.zeros((4, n), dtype=float)
  # Seg 21 shape: right curve, outside left lane drops & stretches wide (-3.32m), inside right lane strong (+1.24m)
  lines[1, :] = -3.32
  lines[2, :] = 1.24
  probs = np.array([0.04, 0.53, 0.98, 0.02], dtype=float)

  res = _lane_center_and_width(lines, probs)
  assert res is not None
  y_center, lane_width, _ = res
  # Must trust strong inside right lane (~1.24 - 1.60 = -0.36m), NOT stretched average (-1.04m)
  assert y_center > -0.60
  assert lane_width < 3.7

  v_ego = 13.7  # ~49.3 km/h
  base = 0.0112
  yaws, rates, t_idxs = _make_trajectory(base, 0.0115, v_ego)
  curv = compute_curve_inner_curvature_assist(
    base, yaws, rates, t_idxs, v_ego, 0.3, 10.0,
    lane_lines=lines, lane_line_probs=probs,
  )
  # Safe inside clearance (1.24m) on a holding right curve must NOT significantly unwind steering mid-corner
  assert curv >= base - 0.0005


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_g80_sharp_curve_inside_line_clearance_releases_tightening_damp(sign):
  n = ModelConstants.IDX_N
  probs = np.array([0.1, 0.9, 0.9, 0.1], dtype=float)

  def _lines_for_inside_clearance(in_clr: float, width: float = 3.4):
    lines = np.zeros((4, n), dtype=float)
    if sign > 0.0:
      lines[2, :] = in_clr
      lines[1, :] = in_clr - width
    else:
      lines[1, :] = -in_clr
      lines[2, :] = width - in_clr
    return lines

  # 1cf--45 shape: v=14.0 m/s (50.4 kph), holding curve, inClr=0.75m (G80 half-width 0.96m -> inside line crossed)
  base_45 = sign * 0.012
  yaws_45, rates_45, t_idxs = _make_trajectory(base_45, base_45, 14.0)
  curv_45 = compute_curve_inner_curvature_assist(
    base_45, yaws_45, rates_45, t_idxs, 14.0, 0.3, 10.0,
    lane_lines=_lines_for_inside_clearance(0.75), lane_line_probs=probs,
  )
  assert sign * (curv_45 - base_45) < -0.001
  assert sign * curv_45 > 0.005

  # 1d2--47 shape: v=17.0 m/s (61.2 kph), holding curve, inClr=0.52m
  base_47 = sign * 0.010
  yaws_47, rates_47, _ = _make_trajectory(base_47, base_47, 17.0)
  curv_47 = compute_curve_inner_curvature_assist(
    base_47, yaws_47, rates_47, t_idxs, 17.0, 0.3, 10.0,
    lane_lines=_lines_for_inside_clearance(0.52), lane_line_probs=probs,
  )
  assert sign * (curv_47 - base_47) < -0.001
  assert sign * curv_47 > 0.004


