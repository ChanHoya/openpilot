from __future__ import annotations

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import car, log
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import N, T_IDXS, X_DIM
from openpilot.selfdrive.controls.lib.stock_accel_boost import AccelBoost, get_accel_boost
from openpilot.selfdrive.controls.lib.stock_curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.stock_long_mpc import (
  COMFORT_BRAKE,
  LEAD_DANGER_FACTOR,
  STOP_DISTANCE,
  StockLongitudinalMpc,
  get_T_FOLLOW,
  get_jerk_factor,
)
from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import (
  A_CRUISE_MIN,
  StockLongitudinalPlanner,
  get_camera_bump_speed_cap_kph,
)
from openpilot.selfdrive.modeld.constants import ModelConstants


class FakeAcadosSolver:
  def __init__(self):
    self.params = {}
    self.cost_W = {}
    self.cost_Zl = {}
    self.reset_calls = 0

  def reset(self):
    self.reset_calls += 1

  def cost_set(self, idx, key, val):
    if key == "W":
      self.cost_W[idx] = np.array(val, copy=True)
    elif key == "Zl":
      self.cost_Zl[idx] = np.array(val, copy=True)

  def set(self, idx, key, val):
    if key == "p":
      self.params[idx] = np.array(val, copy=True)

  def constraints_set(self, idx, key, val):
    pass

  def solve(self):
    return 0

  def get_stats(self, key):
    return [0.001]

  def get(self, idx, key):
    if key == "x":
      return np.array([float(idx) * 2.0, 15.0, 0.25], dtype=float)
    return np.zeros(1, dtype=float)


def _fake_model_v2(*, lead0_a=None, lead1_a=None, yaw_rate=0.0, v_x=20.0, plan_end_x=220.0, action_accel=0.4, should_stop=False):
  t_plan = np.asarray(ModelConstants.T_IDXS, dtype=float)
  pos_x = np.linspace(0.0, plan_end_x, len(t_plan))
  vel_x = np.full(len(t_plan), v_x, dtype=float)
  yaw = np.full(len(t_plan), yaw_rate, dtype=float)
  l0_a = list(lead0_a) if lead0_a is not None else [0.0] * len(ModelConstants.LEAD_T_IDXS)
  l1_a = list(lead1_a) if lead1_a is not None else [0.0] * len(ModelConstants.LEAD_T_IDXS)
  return NS(
    position=NS(x=pos_x.tolist(), t=t_plan.tolist()),
    velocity=NS(x=vel_x.tolist()),
    orientationRate=NS(z=yaw.tolist()),
    leadsV3=[NS(a=l0_a), NS(a=l1_a)],
    action=NS(desiredAcceleration=action_accel, shouldStop=should_stop),
  )


def _fake_radar_lead(*, status=True, d_rel=30.0, v_lead=18.0, a_lead=0.0, a_tau=1.5, model_prob=0.95):
  return NS(status=status, dRel=d_rel, vLead=v_lead, aLeadK=a_lead, aLeadTau=a_tau, modelProb=model_prob)


def _make_sm(*, v_ego=20.0, a_ego=0.0, v_cruise=100.0, personality=log.LongitudinalPersonality.standard,
             roll=0.0, carrot_man=None, lead0=None, lead1=None, model_v2=None, force_decel=False,
             soft_hold=0, long_state=LongCtrlState.pid, standstill=False):
  rs = NS(
    leadOne=lead0 if lead0 is not None else _fake_radar_lead(status=False),
    leadTwo=lead1 if lead1 is not None else _fake_radar_lead(status=False),
  )
  mv2 = model_v2 if model_v2 is not None else _fake_model_v2(v_x=v_ego, plan_end_x=max(v_ego, 1.0) * 10.0)
  services = {
    "carState": NS(vEgo=v_ego, aEgo=a_ego, vCruise=v_cruise, vCluRatio=1.0, standstill=standstill, softHoldActive=soft_hold),
    "controlsState": NS(forceDecel=force_decel, longControlState=long_state),
    "selfdriveState": NS(enabled=True, personality=personality),
    "radarState": rs,
    "modelV2": mv2,
    "liveParameters": NS(valid=True, roll=roll),
  }
  if carrot_man is not None:
    services["carrotMan"] = carrot_man

  class FakeSM(dict):
    def __init__(self, d):
      super().__init__(d)
      self.seen = {k: True for k in d}
      self.alive = {k: True for k in d}
      self.valid = {k: True for k in d}
      now = time.monotonic()
      self.recv_time = {k: now for k in d}
      self.logMonoTime = {k: 100_000_000_000 for k in d}

    def all_checks(self, service_list=None):
      return True

  return FakeSM(services)


def test_stock_mpc_vision_radar_fusion_fallback_and_dual_leads():
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  mpc.set_cur_state(20.0, 0.0)

  # 1) Vision+radar fusion follows Scarab future lead braking (lead0_a < 0) when modelProb > 0.5
  mv2_brake = _fake_model_v2(lead0_a=[0.0, -1.5, -2.5, -2.5, -2.0, -1.0])
  mv2_flat = _fake_model_v2(lead0_a=[0.0] * 6)
  lead_steady = _fake_radar_lead(d_rel=35.0, v_lead=20.0, a_lead=0.0, model_prob=0.95)
  lead_low_prob = _fake_radar_lead(d_rel=35.0, v_lead=20.0, a_lead=0.0, model_prob=0.2)

  fused_xv = mpc.process_lead(mv2_brake.leadsV3[0], lead_steady)
  radar_only_xv = mpc.process_lead(mv2_brake.leadsV3[0], lead_low_prob)
  # Vision predicts braking later in horizon -> predicted speed & position are lower than constant-speed radar extrapolation
  assert fused_xv[-1, 1] < radar_only_xv[-1, 1]
  assert fused_xv[-1, 0] < radar_only_xv[-1, 0]

  # 2) Hard radar decel triggers pessimistic radar fallback even if model is optimistic
  mv2_optimistic = _fake_model_v2(lead0_a=[1.5] * 6)
  lead_hard_brake = _fake_radar_lead(d_rel=12.0, v_lead=8.0, a_lead=-4.0, model_prob=0.95)
  pess_xv = mpc.process_lead(mv2_optimistic.leadsV3[0], lead_hard_brake)
  pure_radar_hard = mpc.process_lead(mv2_optimistic.leadsV3[0], _fake_radar_lead(d_rel=12.0, v_lead=8.0, a_lead=-4.0, model_prob=0.1))
  np.testing.assert_allclose(pess_xv, pure_radar_hard, atol=0.5)

  # 3) Uses both leadOne and leadTwo (selects closer lead1 as source and fills 8 OCP params)
  rs = NS(
    leadOne=_fake_radar_lead(d_rel=60.0, v_lead=25.0, model_prob=0.9),
    leadTwo=_fake_radar_lead(d_rel=18.0, v_lead=10.0, model_prob=0.9),
  )
  mpc.update(mv2_flat, rs, personality=log.LongitudinalPersonality.standard)
  assert mpc.source == log.LongitudinalPlan.LongitudinalPlanSource.lead1
  assert solver.params[0][5] == LEAD_DANGER_FACTOR
  assert solver.params[0][6] == COMFORT_BRAKE
  assert solver.params[0][7] == STOP_DISTANCE

  # 4) All 4 personalities including Carrot's moreRelaxed stay exception-free and strictly ordered
  for p in (
    log.LongitudinalPersonality.aggressive,
    log.LongitudinalPersonality.standard,
    log.LongitudinalPersonality.relaxed,
    log.LongitudinalPersonality.moreRelaxed,
  ):
    assert get_jerk_factor(p) > 0.0
    assert get_T_FOLLOW(p) >= 1.05
  assert (
    get_T_FOLLOW(log.LongitudinalPersonality.aggressive)
    < get_T_FOLLOW(log.LongitudinalPersonality.standard)
    < get_T_FOLLOW(log.LongitudinalPersonality.relaxed)
    < get_T_FOLLOW(log.LongitudinalPersonality.moreRelaxed)
  )


def test_stock_accel_boost_and_curve_speed():
  boost = AccelBoost(dt=0.05)
  mv2_open = _fake_model_v2(v_x=15.0, plan_end_x=200.0)  # avg 20 m/s > 15 m/s
  sm_std = _make_sm(v_ego=15.0, personality=log.LongitudinalPersonality.standard, model_v2=mv2_open)
  boosted = boost.update(sm_std, 0.2, curve_offset=0.0, camera_bump_capped=False)
  assert boosted > 0.2

  # Speed camera cap or curve slowdown disables boost immediately
  capped = boost.update(sm_std, 0.2, curve_offset=0.0, camera_bump_capped=True)
  assert capped == pytest.approx(0.2)

  # Carrot's 4th personality moreRelaxed maps safely with zero boost
  assert get_accel_boost(log.LongitudinalPersonality.moreRelaxed) == (0.0, 0.0)

  cs = CurveSpeed(dt=0.05)
  mv2_curve = _fake_model_v2(v_x=25.0, yaw_rate=0.14)  # 3.5 m/s^2 >= 1.95
  off1 = cs.update(mv2_curve, roll=0.0)
  assert -0.080 <= off1 <= -0.050
  mv2_straight = _fake_model_v2(v_x=25.0, yaw_rate=0.0)
  off2 = cs.update(mv2_straight, roll=0.0)
  assert off1 < off2 <= 0.0
  off3 = cs.update(mv2_straight, roll=0.0)
  assert off2 < off3 <= 0.0
  off4 = cs.update(mv2_straight, roll=0.0)
  assert off4 == pytest.approx(0.0)

  # Curve exit ramp holds AccelBoost at 0 right after curve_offset releases, then ramps smoothly back up
  boost.reset()
  boost.update(sm_std, 0.2, curve_offset=-0.20, camera_bump_capped=False)
  post_exit_imm = boost.update(sm_std, 0.2, curve_offset=0.0, camera_bump_capped=False)
  assert post_exit_imm < boosted
  for _ in range(40):
    post_exit_settled = boost.update(sm_std, 0.2, curve_offset=0.0, camera_bump_capped=False)
  assert post_exit_settled > post_exit_imm


def test_stock_longitudinal_planner_hybrid_camera_bump_cap_and_publish():
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15)
  fake_params = NS(get_int=lambda key: 140 if key == "AutoNaviSpeedDecelRate" else 0)
  planner = StockLongitudinalPlanner(cp, init_v=20.0, mpc=mpc, params=fake_params)

  # 1) Camera/bump desiredSource caps vCruise, while curve/route source leaves openpilot 1.0 untouched
  sm_cam = _make_sm(v_ego=22.0, v_cruise=100.0, carrot_man=NS(desiredSpeed=60, desiredSource="cam"))
  eff_cam, capped_cam, src_cam = get_camera_bump_speed_cap_kph(sm_cam, 100.0)
  assert (eff_cam, capped_cam, src_cam) == (60.0, True, "cam")

  sm_route = _make_sm(v_ego=22.0, v_cruise=100.0, carrot_man=NS(desiredSpeed=55, desiredSource="route"))
  eff_route, capped_route, _ = get_camera_bump_speed_cap_kph(sm_route, 100.0)
  assert (eff_route, capped_route) == (100.0, False)

  # 2) Under camera slowdown, cruise allows configured -1.4 m/s^2 instead of stock -0.5 m/s^2
  planner.update(sm_cam)
  assert planner.camera_bump_capped is True
  assert planner.v_cruise_kph == 60.0
  assert planner.output_v_target_now == pytest.approx(22.0)

  # 3) Publish fills both standard and Carrot UI compatibility fields
  sent = []
  pm = NS(send=lambda svc, msg: sent.append((svc, msg)))
  planner.publish(sm_cam, pm, planner_execution_time=0.002)
  assert len(sent) == 1
  svc, msg = sent[0]
  assert svc == "longitudinalPlan"
  assert msg.valid is True
  lp = msg.longitudinalPlan
  assert lp.vTargetNow == pytest.approx(22.0)
  assert lp.cruiseTarget == pytest.approx(60.0)
  assert lp.allowThrottle is True
  assert lp.tFollow > 0.0
  assert A_CRUISE_MIN == -0.5


def test_stock_should_stop_and_hyundai_ki_anti_creep():
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import stock_should_stop

  stopped_lead = _fake_radar_lead(status=True, d_rel=3.8, v_lead=0.2)
  moving_lead = _fake_radar_lead(status=True, d_rel=3.8, v_lead=1.5)
  far_lead = _fake_radar_lead(status=True, d_rel=6.0, v_lead=0.0)

  # Close stopped lead delays stop latch to <= 0.38 m/s (avoids 2.5 kph StopReq clunk),
  # while bumper-close stopped lead (<= 2.8m) still latches early at <= 0.65 m/s.
  assert stock_should_stop(0.35, -0.25, v_ego_stopping=0.3, radar_lead=stopped_lead) is True
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=stopped_lead) is False
  bumper_stopped_lead = _fake_radar_lead(status=True, d_rel=2.5, v_lead=0.2)
  assert stock_should_stop(0.60, -0.25, v_ego_stopping=0.3, radar_lead=bumper_stopped_lead) is True
  # Moving lead, positive accel target, or far lead must not trigger early stop
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=moving_lead) is False
  assert stock_should_stop(0.65, 0.15, v_ego_stopping=0.3, radar_lead=stopped_lead) is False
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=far_lead) is False
  # Standard fallback below v_ego_stopping still applies without lead
  assert stock_should_stop(0.25, -0.1, v_ego_stopping=0.3, radar_lead=None) is True
  assert stock_should_stop(0.55, -0.1, v_ego_stopping=0.3, radar_lead=None) is False

  # Hyundai OP 1.0 with kiV=[0.0] gets braking-only low-speed integral gains that fade to 0 by 6 m/s
  cp_hyundai = NS(
    brand="hyundai",
    flags=0,
    openpilotLongitudinalControl=True,
    longitudinalTuning=NS(kpBP=[0.0], kpV=[1.0], kiBP=[0.0], kiV=[0.0], kf=1.0),
    stopAccel=-2.0,
    stoppingDecelRate=0.8,
  )
  lc_stock = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  assert lc_stock.pid._k_p == ([0.0], [0.0])
  assert lc_stock.pid._k_i == ([0.0, 3.0, 6.0], [0.22, 0.12, 0.0])
  assert lc_stock.pid.k_f == 1.0

  # Verify braking positive-integral anti-windup, downhill gravity feedforward, and flat highway pure feedforward
  def _make_cs(v_ego, a_ego, standstill=False):
    return NS(
      vEgo=v_ego, aEgo=a_ego, brakePressed=False, gasPressed=False, standstill=standstill,
      carrotCruise=0, softHoldActive=0, cruiseState=NS(standstill=False), vCruise=100.0,
    )

  def _make_plan(a_target):
    return NS(
      aTarget=a_target, vTargetNow=0.0, jTargetNow=0.0, shouldStop=False,
      longitudinalPlanSource="lead0", fcw=False, cruiseTarget=100.0,
      cruiseCoastingTarget=0.0, cruiseCoastingPercent=0,
    )

  empty_rs = NS(leadOne=NS(status=False), leadTwo=NS(status=False))
  # Downhill braking feedforward at low speed (v=1.5 m/s, pitch=-0.06, aTarget=-0.60, aEgo=-0.60)
  lc_dh = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_dh, _, _ = lc_dh.update(True, _make_cs(1.5, -0.60), _make_plan(-0.60), [-3.5, 2.0], 0.0, empty_rs, pitch=-0.06)
  out_flat, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, _make_cs(1.5, -0.60), _make_plan(-0.60), [-3.5, 2.0], 0.0, empty_rs, pitch=0.0,
  )
  assert out_dh < out_flat - 0.20

  # Positive integral windup is cleared before braking updates
  lc_aw = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_aw.pid.i = 0.25
  out_aw, _, _ = lc_aw.update(True, _make_cs(1.5, -0.50), _make_plan(-0.50), [-3.5, 2.0], 0.0, empty_rs, pitch=0.0)
  assert lc_aw.pid.i <= 0.0
  assert out_aw <= -0.50 + 1e-6

  # Highway speed (>= 15 m/s) stays pure feedforward (kp=0, ki=0, dh_ff=0)
  lc_hw = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_hw, _, _ = lc_hw.update(True, _make_cs(16.7, 0.20), _make_plan(-0.80), [-3.5, 2.0], 0.0, empty_rs, pitch=-0.06)
  assert out_hw == pytest.approx(-0.80, abs=1e-6)

  # (a) Standstill launch freezes PID (pure FF, zero windup before wheel-speed unstick spike)
  lc_launch = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_launch, _, _ = lc_launch.update(True, _make_cs(0.0, 0.0, standstill=True), _make_plan(0.35), [-3.5, 2.0], 0.0, empty_rs)
  assert out_launch == pytest.approx(0.35, abs=1e-6)
  assert lc_launch.pid.i == 0.0

  # (b) Brake-to-accel transition clears negative integral immediately (no brake-drag tail)
  lc_b2a = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_b2a.pid.i = -0.25
  out_b2a, _, _ = lc_b2a.update(True, _make_cs(1.5, -0.20), _make_plan(0.10), [-3.5, 2.0], 0.0, empty_rs)
  assert lc_b2a.pid.i == 0.0
  assert out_b2a >= 0.10 - 1e-6

  # (c) Speed ceiling (>= 6.0 m/s) clears stale negative integral even during braking
  lc_ceil = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_ceil.pid.i = -0.15
  lc_ceil.update(True, _make_cs(7.0, -0.50), _make_plan(-0.50), [-3.5, 2.0], 0.0, empty_rs)
  assert lc_ceil.pid.i == 0.0

  # (d) Low-speed flat torque-converter creep braking feedforward
  lc_creep = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_creep, _, _ = lc_creep.update(True, _make_cs(0.8, -0.40), _make_plan(-0.40), [-3.5, 2.0], 0.0, empty_rs, pitch=0.0)
  assert out_creep < -0.50

  # (e) Low-speed 5..25 kph shift-deadband accel feedforward without integral windup
  lc_acc_ff = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  for _ in range(25):
    out_acc_ff, _, _ = lc_acc_ff.update(True, _make_cs(2.5, 0.10), _make_plan(0.40), [-3.5, 2.0], 0.0, empty_rs)
  assert 0.45 <= out_acc_ff <= 0.52
  assert lc_acc_ff.pid.i == 0.0

  # Explicit non-zero KI or non-Hyundai keeps CP KI unchanged
  cp_toyota = NS(
    brand="toyota",
    flags=0,
    openpilotLongitudinalControl=True,
    longitudinalTuning=NS(kpBP=[0.0], kpV=[0.0], kiBP=[0.0], kiV=[0.1], kf=1.0),
    stopAccel=-2.0,
    stoppingDecelRate=0.8,
  )
  lc_toyota = LongControl(cp_toyota, stock_longitudinal_mode=True)
  assert lc_toyota.pid._k_i == ([0.0], [0.1])

  # Carrot mode Hyundai fixed tuning remains untouched
  lc_carrot = LongControl(cp_hyundai, stock_longitudinal_mode=False)
  assert lc_carrot.pid._k_i == ([0.0], [0.0])
  assert lc_carrot.pid._k_p == ([0.0], [1.0])


def test_stock_accel_boost_open_road_cruise_catchup_and_gates():
  from openpilot.selfdrive.controls.lib.stock_accel_boost import get_open_road_cruise_bias

  assert get_open_road_cruise_bias(log.LongitudinalPersonality.moreRelaxed) == pytest.approx(0.18)
  assert get_open_road_cruise_bias(log.LongitudinalPersonality.relaxed) == pytest.approx(0.22)
  assert get_open_road_cruise_bias(log.LongitudinalPersonality.standard) == pytest.approx(0.32)
  assert get_open_road_cruise_bias(log.LongitudinalPersonality.aggressive) == pytest.approx(0.45)

  boost = AccelBoost(dt=0.05)
  # Plan barely ahead of current speed (0 m/s ahead) -> legacy gate is weak, open-road assist lifts acceleration
  mv2_flat = _fake_model_v2(v_x=15.0, plan_end_x=150.0)
  sm_open = _make_sm(v_ego=15.0, v_cruise=90.0, personality=log.LongitudinalPersonality.moreRelaxed, model_v2=mv2_flat)
  out = 0.05
  for _ in range(40):
    out = boost.update(sm_open, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=False)
  assert out > 0.18

  # Any safety gate drops open-road cruise bias immediately
  assert boost.update(sm_open, 0.05, curve_offset=-0.05, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=False) == pytest.approx(0.05)
  boost.update(sm_open, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=False)
  assert boost.update(sm_open, 0.05, curve_offset=0.0, camera_bump_capped=True, v_cruise=25.0, should_stop_e2e=False) == pytest.approx(0.05)
  assert boost.update(sm_open, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=True) == pytest.approx(0.05)
  assert boost.update(sm_open, -0.20, curve_offset=0.0, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=False) == pytest.approx(-0.20)

  sm_lead = _make_sm(
    v_ego=15.0, v_cruise=90.0, personality=log.LongitudinalPersonality.moreRelaxed, model_v2=mv2_flat,
    lead0=_fake_radar_lead(status=True, d_rel=35.0, v_lead=15.0),
  )
  assert boost.update(sm_lead, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=25.0, should_stop_e2e=False) == pytest.approx(0.05)
  assert boost.cruise_bias_filter.x == pytest.approx(0.0)


def test_stock_mpc_scc11_vision_recovery_and_far_phantom_guard():
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  mpc.set_cur_state(15.0, 0.0)

  # 1) SCC11 lead carries radar modelProb=0.0, but modelV2.leadsV3[0] matches distance/speed with prob=0.95 -> fusion activates
  ml_brake = NS(prob=0.95, x=[31.5], v=[14.0], a=[0.0, -1.5, -2.5, -2.5, -2.0, -1.0])
  ml_flat = NS(prob=0.95, x=[31.5], v=[14.0], a=[0.0] * 6)
  scc_lead = NS(status=True, radar=True, yRel=0.0, dRel=30.0, vLead=14.0, aLeadK=0.0, aLeadTau=1.5, modelProb=0.0)

  fused_xv = mpc.process_lead(ml_brake, scc_lead, e2e_accel=0.0)
  flat_xv = mpc.process_lead(ml_flat, scc_lead, e2e_accel=0.0)
  assert fused_xv[-1, 1] < flat_xv[-1, 1]
  assert fused_xv[-1, 0] < flat_xv[-1, 0]

  # 2) Far uncorroborated SCC11 target (dRel=50, yRel=0, low vision prob, E2E clear) clamps extreme -3.7 aLead spike
  mpc.set_cur_state(23.0, 0.0)
  ml_clear = NS(prob=0.10, x=[85.0], v=[21.0], a=[0.0] * 6)
  scc_phantom = NS(status=True, radar=True, yRel=0.0, dRel=50.0, vLead=14.0, aLeadK=-3.7, aLeadTau=1.5, modelProb=0.0)
  scc_mild = NS(status=True, radar=True, yRel=0.0, dRel=50.0, vLead=14.0, aLeadK=-0.5, aLeadTau=1.5, modelProb=0.0)
  guarded_xv = mpc.process_lead(ml_clear, scc_phantom, e2e_accel=0.02)
  mild_xv = mpc.process_lead(ml_clear, scc_mild, e2e_accel=0.02)
  np.testing.assert_allclose(guarded_xv, mild_xv, atol=1e-6)

  # 3) Close range (<= 35m) or E2E braking must NOT clamp radar deceleration
  scc_close = NS(status=True, radar=True, yRel=0.0, dRel=25.0, vLead=10.0, aLeadK=-3.7, aLeadTau=1.5, modelProb=0.0)
  scc_close_mild = NS(status=True, radar=True, yRel=0.0, dRel=25.0, vLead=10.0, aLeadK=-0.5, aLeadTau=1.5, modelProb=0.0)
  assert mpc.process_lead(ml_clear, scc_close, e2e_accel=0.02)[2, 1] < mpc.process_lead(ml_clear, scc_close_mild, e2e_accel=0.02)[2, 1]
  assert mpc.process_lead(ml_clear, scc_phantom, e2e_accel=-0.5)[2, 1] < mild_xv[2, 1]


def test_stock_curve_speed_progressive_roll_and_apex_release():
  cs = CurveSpeed(dt=0.05)
  # Below 1.95 m/s^2 -> zero offset
  mild = _fake_model_v2(v_x=20.0, yaw_rate=0.08)  # 1.6 m/s^2
  assert cs.update(mild, roll=0.0) == pytest.approx(0.0)

  # Moderate 2.45 m/s^2 -> converges to ~ -0.45 m/s^2
  mod = _fake_model_v2(v_x=20.0, yaw_rate=0.1225)
  for _ in range(30):
    off_mod = cs.update(mod, roll=0.0)
  assert -0.50 <= off_mod <= -0.40

  # Severe 3.30 m/s^2 -> stronger than moderate, up to ~ -1.12 m/s^2
  sev = _fake_model_v2(v_x=20.0, yaw_rate=0.165)
  for _ in range(40):
    off_sev = cs.update(sev, roll=0.0)
  assert off_sev < -0.95

  # Banked roll reduces effective lateral acceleration
  cs_flat = CurveSpeed(dt=0.05)
  cs_bank = CurveSpeed(dt=0.05)
  for _ in range(30):
    a_flat = cs_flat.update(mod, roll=0.0)
    a_bank = cs_bank.update(mod, roll=0.06)
  assert a_bank > a_flat

  # Apex unwinding releases target below constant-entry value
  cs_entry = CurveSpeed(dt=0.05)
  cs_exit = CurveSpeed(dt=0.05)
  apex_curve = _fake_model_v2(v_x=20.0, yaw_rate=0.115)  # 2.3 m/s^2 ahead, k=0.00575
  for _ in range(25):
    e_val = cs_entry.update(apex_curve, roll=0.0, v_ego=20.0, current_curvature=0.0055)
    x_val = cs_exit.update(apex_curve, roll=0.0, v_ego=20.0, current_curvature=0.0110)
  assert x_val > e_val


def test_camera_bump_cruise_accel_soft_onset_and_large_overspeed():
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import get_camera_bump_cruise_accel

  # Small/moderate overspeed (3.0 m/s = 10.8 km/h): ramps gently at t=0.0..1.0s instead of snapping to -1.20
  a_prev = 0.0
  seq = []
  for i in range(30):
    a_prev = get_camera_bump_cruise_accel(27.0, 30.0, a_prev, a_prev, 0.05, 1.20, i * 0.05)
    seq.append(a_prev)
  assert seq[0] > -0.05
  assert seq[5] > -0.25   # at 0.3s, still gentle coast (old code hit -1.20!)
  assert seq[19] < -0.45  # by 1.0s, smoothly building firm decel
  assert seq[-1] <= -0.85
  assert seq[-1] < seq[19] < seq[5] < seq[0]

  # Large overspeed (8.0 m/s = 28.8 km/h): urgency overrides soft onset so decel builds faster and hits -1.20
  a_urg = 0.0
  urg_seq = []
  for i in range(35):
    a_urg = get_camera_bump_cruise_accel(22.0, 30.0, a_urg, a_urg, 0.05, 1.20, i * 0.05)
    urg_seq.append(a_urg)
  assert urg_seq[19] < seq[19]
  assert urg_seq[-1] <= -1.15


def test_stock_comfort_shaper_creep_scurve_limo_stop_and_emergency():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  sh = StockComfortShaper(dt=0.05)
  # 1) Low-speed traffic creep gap-opening surge (10 km/h, lead 10m): capped smoothly instead of 1.98 m/s^2
  outs = []
  for _ in range(35):
    r = sh.shape(a_raw=1.95, v_ego=10.0 / 3.6, lead_status=True, d_rel=10.0, v_rel=2.0, v_lead=17.0 / 3.6, a_lead=1.0)
    outs.append(r.a_target)
  assert outs[0] < 0.05
  assert max(outs) <= 1.22
  # S-curve onset bend: early step smaller than mid-ramp step
  assert (outs[1] - outs[0]) <= (outs[20] - outs[19]) + 1e-4 or outs[20] >= max(outs) - 1e-4

  # 2) Post-curve exit softening caps upward jerk
  sh.reset(0.0)
  sh.shape(a_raw=-0.50, v_ego=18.0, curve_offset=-0.50)
  r_exit = sh.shape(a_raw=1.35, v_ego=18.0, curve_offset=0.0)
  assert r_exit.a_target < 0.0  # slew-limited from -0.50 toward 1.35
  sh.reset(0.0)
  sh.curve_exit_timer = 1.6
  r_exit2 = sh.shape(a_raw=1.35, v_ego=18.0, curve_offset=0.0)
  assert r_exit2.a_target <= 0.65 * 0.05 + 1e-4

  # 3) Final-stop limousine flare softens braking near stop with room remaining
  sh.reset(-0.80)
  r_limo = sh.shape(a_raw=-0.90, v_ego=1.5, pitch=0.0, lead_status=True, d_rel=7.5, v_rel=-0.5, v_lead=1.0, a_lead=0.0)
  assert r_limo.stop_flared is True
  assert r_limo.a_target > -0.90

  # 4) Emergency braking & FCW bypass immediately
  sh.reset(0.50)
  r_emerg = sh.shape(a_raw=-2.60, v_ego=15.0, lead_status=True, d_rel=12.0, v_rel=-5.0, v_lead=10.0)
  assert r_emerg.a_target == pytest.approx(-2.60)
  assert r_emerg.shaped is False


def test_stock_comfort_shaper_lead_anticipation_and_lc_damper():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  sh = StockComfortShaper(dt=0.05)
  # Early lead deceleration anticipation pulls positive/neutral target down to coast/pre-decel
  for _ in range(12):
    r_ant = sh.shape(
      a_raw=0.0, v_ego=18.0, lead_status=True, lead_radar=True,
      d_rel=25.0, v_rel=-1.5, v_lead=16.5, a_lead=-1.4, t_follow=1.45,
    )
  assert r_ant.lead_anticipated is True
  assert r_ant.a_target < -0.20

  # Newly acquired non-urgent lead braking shock is damped
  sh.reset(0.0)
  r_acq = sh.shape(
    a_raw=-1.60, v_ego=15.0, lead_status=True, lead_radar=True,
    d_rel=28.0, v_rel=-2.0, v_lead=13.0, a_lead=-0.3,
  )
  assert r_acq.a_target > -1.0


def test_stock_comfort_shaper_close_lead_departure_not_bypassed():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  sh = StockComfortShaper(dt=0.05)
  # Departing behind a close lead (d_rel=4.5m < 8.5m, v_rel=+2.5 m/s) must be capped & S-curve limited
  outs = []
  for _ in range(40):
    r = sh.shape(
      a_raw=1.95, v_ego=1.5, lead_status=True, lead_radar=True,
      d_rel=4.5, v_rel=2.5, v_lead=4.0, a_lead=1.2,
    )
    outs.append(r.a_target)
  assert outs[0] < 0.05
  assert max(outs) <= 1.22

  # Braking/closing behind a close lead (d_rel=7.0m, v_rel=-1.2 m/s) must still bypass dampers immediately
  sh.reset(0.0)
  r_close = sh.shape(
    a_raw=-1.60, v_ego=4.0, lead_status=True, lead_radar=True,
    d_rel=7.0, v_rel=-1.2, v_lead=2.8, a_lead=-0.5,
  )
  assert r_close.a_target == pytest.approx(-1.60)
  assert r_close.shaped is False


def test_stock_comfort_shaper_fast_release_limo_close_and_pitch():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import get_camera_bump_cruise_accel

  # 1) Fast brake release when lead cuts out (prev=-1.80 -> target=+0.10): 4.5 m/s^3 (0.225/tick)
  sh = StockComfortShaper(dt=0.05)
  sh.reset(-1.80)
  r1 = sh.shape(a_raw=0.10, v_ego=8.0, lead_status=False)
  assert r1.a_target == pytest.approx(-1.80 + 4.50 * 0.05, abs=1e-4)

  # Single-step clamp at +0.05 when releasing from negative brake straight to strong positive accel
  sh.reset(-0.18)
  r_cross = sh.shape(a_raw=1.20, v_ego=8.0, lead_status=False)
  assert r_cross.a_target <= 0.05 + 1e-6

  # Downhill lead-following brake release stays gentle (<=1.4 m/s^3)
  sh.reset(-1.20)
  r_dh = sh.shape(a_raw=-0.20, v_ego=8.0, pitch=-0.06, lead_status=True, d_rel=12.0, v_rel=0.2, v_lead=8.2)
  assert r_dh.a_target == pytest.approx(-1.20 + 1.40 * 0.05, abs=1e-4)

  # 2) Flat urban limousine stop with sufficient margin (d=6.8m, v=1.6 m/s) flares smoothly
  sh.reset(-0.90)
  r_limo2 = sh.shape(a_raw=-0.90, v_ego=1.6, pitch=0.0, lead_status=True, d_rel=6.8, v_rel=-0.3, v_lead=1.3, a_lead=0.0)
  assert r_limo2.stop_flared is True
  assert r_limo2.a_target > -0.90

  # 3) Pitch feedforward is 0 on flat roads, boosts uphill departure (>2.5%) & downhill camera decel (<-2.5%)
  sh_flat = StockComfortShaper(dt=0.05)
  sh_up = StockComfortShaper(dt=0.05)
  sh_flat.reset(0.40)
  sh_up.reset(0.40)
  r_flat = sh_flat.shape(a_raw=0.50, v_ego=2.0, pitch=0.01, lead_status=False)
  r_up = sh_up.shape(a_raw=0.50, v_ego=2.0, pitch=0.06, lead_status=False)
  assert r_up.a_target > r_flat.a_target

  a_cam_flat = get_camera_bump_cruise_accel(27.0, 30.0, 0.0, 0.0, 0.05, 1.20, 0.0, pitch=0.0)
  a_cam_dh = get_camera_bump_cruise_accel(27.0, 30.0, 0.0, 0.0, 0.05, 1.20, 0.0, pitch=-0.06)
  assert a_cam_dh <= a_cam_flat
  # Over 2.0s, downhill reaches stronger decel ceiling than flat once past jerk-limited ramp
  af = ad = 0.0
  for i in range(40):
    af = get_camera_bump_cruise_accel(27.0, 30.0, af, af, 0.05, 1.20, i * 0.05, pitch=0.0)
    ad = get_camera_bump_cruise_accel(27.0, 30.0, ad, ad, 0.05, 1.20, i * 0.05, pitch=-0.06)
  assert ad < af


def test_stock_traffic_state_observer_and_hda_ramp_gate():
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import StockTrafficStateObserver

  obs = StockTrafficStateObserver(dt=0.05)
  # Non-signal guards suppress red state
  for _ in range(10):
    assert obs.update(
      source="e2e", e2e_accel=-1.0, e2e_should_stop=False, v_ego=10.0, output_a_target=-1.0,
      lead_status=False, d_rel=999.0, camera_bump_capped=True, curve_offset=0.0, lat_accel=0.0,
    ) == 0

  # Genuine E2E stop latches state=1 after 0.25s debounce, then transitions to green=2 on clear
  for _ in range(6):
    st = obs.update(
      source="e2e", e2e_accel=-0.9, e2e_should_stop=True, v_ego=2.0, output_a_target=-0.9,
      lead_status=False, d_rel=999.0, camera_bump_capped=False, curve_offset=0.0, lat_accel=0.0,
    )
  assert st == 1
  st_green = obs.update(
    source="e2e", e2e_accel=0.4, e2e_should_stop=False, v_ego=0.2, output_a_target=0.2,
    lead_status=False, d_rel=999.0, camera_bump_capped=False, curve_offset=0.0, lat_accel=0.0,
  )
  assert st_green == 2
  # Green pulse expires after 2.0s back to 0
  for _ in range(42):
    st_after = obs.update(
      source="e2e", e2e_accel=0.4, e2e_should_stop=False, v_ego=3.0, output_a_target=0.4,
      lead_status=False, d_rel=999.0, camera_bump_capped=False, curve_offset=0.0, lat_accel=0.0,
    )
  assert st_after == 0

  # hda_ramp gate respects allow_hda_ramp
  sm_ramp = _make_sm(v_ego=25.0, v_cruise=100.0, carrot_man=NS(desiredSpeed=65, desiredSource="hda_ramp"))
  assert get_camera_bump_speed_cap_kph(sm_ramp, 100.0, allow_hda_ramp=False) == (100.0, False, "")
  assert get_camera_bump_speed_cap_kph(sm_ramp, 100.0, allow_hda_ramp=True) == (65.0, True, "hda_ramp")


def test_stock_accel_boost_highway_gap_close_and_section_below_cap():
  # 1) Highway lead beyond desired_follow_dist + 4m triggers gentle gap-closing boost
  boost = AccelBoost(dt=0.05)
  mv2_flat = _fake_model_v2(v_x=26.0, plan_end_x=260.0)
  sm_wide = _make_sm(
    v_ego=26.0, v_cruise=120.0, personality=log.LongitudinalPersonality.aggressive, model_v2=mv2_flat,
    lead0=_fake_radar_lead(status=True, d_rel=50.0, v_lead=27.0, a_lead=0.1),
  )
  out = 0.05
  for _ in range(40):
    out = boost.update(sm_wide, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=33.3, desired_follow_dist=33.0)
  assert out > 0.25

  # Within desired_follow_dist + 4m -> no extra gap-close boost
  boost.reset()
  sm_close = _make_sm(
    v_ego=26.0, v_cruise=120.0, personality=log.LongitudinalPersonality.aggressive, model_v2=mv2_flat,
    lead0=_fake_radar_lead(status=True, d_rel=35.0, v_lead=26.0, a_lead=0.0),
  )
  out_close = boost.update(sm_close, 0.05, curve_offset=0.0, camera_bump_capped=False, v_cruise=33.3, desired_follow_dist=33.0)
  assert out_close == pytest.approx(0.05, abs=0.05)

  # 2) Section cap at 129 kph does NOT kill boost when cruising at 98 kph (31 kph below cap)
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15)
  planner = StockLongitudinalPlanner(cp, init_v=27.2, mpc=mpc, params=NS(get_int=lambda _k: 120))
  sm_sec = _make_sm(
    v_ego=27.2, v_cruise=140.0, personality=log.LongitudinalPersonality.aggressive,
    model_v2=_fake_model_v2(v_x=27.2, plan_end_x=272.0, action_accel=0.05),
    carrot_man=NS(desiredSpeed=129, desiredSource="hda_section"),
    lead0=_fake_radar_lead(status=True, d_rel=55.0, v_lead=28.5, a_lead=0.1),
  )
  for _ in range(30):
    planner.update(sm_sec)
  assert planner.camera_bump_capped is True
  assert planner.v_cruise_kph == 129.0
  # Far below cap -> boost remains active rather than flat 0.05
  assert planner.accel_boost.cruise_bias_filter.x > 0.15


def test_stock_comfort_shaper_far_lead_kinematic_envelope_and_emergency():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # 1) Far stable lead (100m, 131 kph vs 105 kph, aLead=-0.08): -1.62 softened cleanly toward ~ -0.78
  sh1 = StockComfortShaper(dt=0.05)
  sh1.reset(0.0)
  for _ in range(25):
    r1 = sh1.shape(
      a_raw=-1.62, v_ego=131.1 / 3.6, lead_status=True, lead_radar=True,
      d_rel=100.1, v_rel=-7.2, v_lead=105.2 / 3.6, a_lead=-0.08, t_follow=1.05,
    )
  assert -1.00 <= r1.a_target <= -0.55

  # 2) Far stable lead (77m, 118 kph vs 86 kph, aLead=-0.13): -2.32 softened instead of slamming -2.32
  sh2 = StockComfortShaper(dt=0.05)
  sh2.reset(0.0)
  for _ in range(30):
    r2 = sh2.shape(
      a_raw=-2.32, v_ego=118.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=77.2, v_rel=-8.8, v_lead=86.4 / 3.6, a_lead=-0.13, t_follow=1.05,
    )
  assert -1.65 <= r2.a_target <= -1.05

  # 3) Hard-braking lead at 65m (aLead=-2.37, aRaw=-3.52): instant full emergency bypass!
  sh3 = StockComfortShaper(dt=0.05)
  sh3.reset(0.0)
  r3 = sh3.shape(
    a_raw=-3.52, v_ego=100.5 / 3.6, lead_status=True, lead_radar=True,
    d_rel=65.5, v_rel=-9.4, v_lead=67.2 / 3.6, a_lead=-2.37, t_follow=1.05,
  )
  assert r3.a_target == pytest.approx(-3.52)
  assert r3.shaped is False

  # 4) Sudden raw lead brake after steady coasting (lagged a_lead_f near 0): must bypass immediately!
  sh4 = StockComfortShaper(dt=0.05)
  sh4.reset(0.0)
  for _ in range(10):
    sh4.shape(
      a_raw=-0.2, v_ego=109.4 / 3.6, lead_status=True, lead_radar=True,
      d_rel=74.0, v_rel=-4.0, v_lead=95.0 / 3.6, a_lead=0.0, t_follow=1.05,
    )
  r4 = sh4.shape(
    a_raw=-2.50, v_ego=109.4 / 3.6, lead_status=True, lead_radar=True,
    d_rel=73.0, v_rel=-10.3, v_lead=72.4 / 3.6, a_lead=-1.8, t_follow=1.05,
  )
  assert r4.a_target == pytest.approx(-2.50)
  assert r4.shaped is False


def test_stock_op10_20261223_blinker_stop_ramp_curve_and_urban_tfollow():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import stock_should_stop

  # 1) Blinker-on with lc=off (seg 4 t=245.54) must NOT freeze braking at -0.25
  sh = StockComfortShaper(dt=0.05)
  sh.reset(-0.49)
  r_bl = sh.shape(
    a_raw=-1.50, v_ego=45.5 / 3.6, lead_status=True, lead_radar=True,
    d_rel=13.4, v_rel=-0.6, v_lead=43.3 / 3.6, a_lead=-2.0,
    blinker_active=True, lane_change_active=False,
  )
  assert r_bl.a_target < -0.50
  assert r_bl.a_target != pytest.approx(-0.25, abs=0.02)

  # 2) Smooth stop at d=3.6m does NOT slam to -1.60; bumper-only creep (<2.8m) gently holds <= -0.60
  sh.reset(-1.05)
  r_stop_smooth = sh.shape(
    a_raw=-1.05, v_ego=1.2, lead_status=True, lead_radar=True,
    d_rel=3.6, v_rel=-1.0, v_lead=0.2, a_lead=0.0,
  )
  assert r_stop_smooth.a_target >= -1.10

  sh.reset(-0.10)
  r_stop_bumper = sh.shape(
    a_raw=-0.10, v_ego=0.8, lead_status=True, lead_radar=True,
    d_rel=2.5, v_rel=-0.7, v_lead=0.1, a_lead=0.0,
  )
  assert r_stop_bumper.a_target <= -0.60

  # Low-speed 2-stage stop anti-bounce limits upward brake release rate to <= 1.10 m/s^3
  sh.reset(-1.20)
  r_anti_bounce = sh.shape(
    a_raw=-0.40, v_ego=4.0, lead_status=True, lead_radar=True,
    d_rel=10.0, v_rel=-0.5, v_lead=3.5, a_lead=-0.8,
  )
  assert r_anti_bounce.a_target <= -1.20 + 1.10 * 0.05 + 1e-4

  # 3) Post-departure catch-up S-ramp-up matches manual gas (~1.0 m/s^3) without starving
  sh.reset(0.0)
  outs = []
  for _ in range(40):
    outs.append(sh.shape(
      a_raw=1.95, v_ego=10.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=10.0, v_rel=2.0, v_lead=17.0 / 3.6, a_lead=1.0,
    ).a_target)
  assert max(outs) <= 1.18 + 1e-6
  assert outs[10] >= 0.45

  # 4) Speed-aware T_FOLLOW & STOP_DISTANCE balance urban crawl & downhill margin while keeping >= 50 kph unchanged
  from openpilot.selfdrive.controls.lib.stock_long_mpc import get_STOP_DISTANCE
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive, v_ego=2.0) == pytest.approx(0.95)
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive, v_ego=14.0) == pytest.approx(1.05)
  assert get_T_FOLLOW(log.LongitudinalPersonality.standard, v_ego=2.0) == pytest.approx(1.12)
  assert get_T_FOLLOW(log.LongitudinalPersonality.standard, v_ego=14.0) == pytest.approx(1.30)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=0.0) == pytest.approx(4.5)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.standard, v_ego=0.0) == pytest.approx(4.8)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.relaxed, v_ego=0.0) == pytest.approx(5.4)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=14.0) == pytest.approx(6.0)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=0.0, pitch=-0.06) > 5.0
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.standard, v_ego=0.0, pitch=-0.06) > 5.3
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive) == pytest.approx(1.05)

  # 5) stock_should_stop releases departing lead (>= 0.55 m/s) while holding stopped lead
  assert stock_should_stop(0.35, -0.25, v_ego_stopping=0.3, radar_lead=_fake_radar_lead(status=True, d_rel=3.8, v_lead=0.7)) is False
  assert stock_should_stop(0.35, -0.25, v_ego_stopping=0.3, radar_lead=_fake_radar_lead(status=True, d_rel=3.8, v_lead=0.2)) is True

  # 6) Steep curve (3.3 m/s^2) onset ramps decisively within 0.75s
  cs = CurveSpeed(dt=0.05)
  sh_c = StockComfortShaper(dt=0.05)
  sh_c.reset(0.0)
  sev = _fake_model_v2(v_x=20.0, yaw_rate=0.165)
  for _ in range(15):
    c_off = cs.update(sev, roll=0.0)
    r_c = sh_c.shape(a_raw=-1.20, v_ego=20.0, curve_offset=-1.20)
  assert c_off <= -0.70
  assert r_c.a_target <= -0.90

  # 7) AccelBoost low-speed departing lead gently boosts on flat (d > 5.0m); downhill or braking lead adds 0.0
  boost = AccelBoost(dt=0.05)
  sm_dep = _make_sm(
    v_ego=1.0, v_cruise=54.0, personality=log.LongitudinalPersonality.aggressive,
    model_v2=_fake_model_v2(v_x=1.0, plan_end_x=15.0),
    lead0=_fake_radar_lead(status=True, d_rel=6.0, v_lead=2.5, a_lead=0.8),
  )
  out_dep = 0.20
  for _ in range(30):
    out_dep = boost.update(sm_dep, 0.20, curve_offset=0.0, camera_bump_capped=False, v_cruise=15.0, desired_follow_dist=6.0, pitch=0.0)
  assert out_dep > 0.30

  boost.reset()
  boost.update(sm_dep, 0.20, curve_offset=0.0, camera_bump_capped=False, v_cruise=15.0, desired_follow_dist=6.0, pitch=-0.05)
  assert boost.cruise_bias_filter.x == pytest.approx(0.0)

  boost.reset()
  sm_brk = _make_sm(
    v_ego=1.0, v_cruise=54.0, personality=log.LongitudinalPersonality.aggressive,
    model_v2=_fake_model_v2(v_x=1.0, plan_end_x=15.0),
    lead0=_fake_radar_lead(status=True, d_rel=6.0, v_lead=2.5, a_lead=-0.5),
  )
  out_brk = boost.update(sm_brk, 0.20, curve_offset=0.0, camera_bump_capped=False, v_cruise=15.0, desired_follow_dist=6.0, pitch=0.0)
  assert boost.cruise_bias_filter.x == pytest.approx(0.0)
  assert out_dep > out_brk + 0.10


def test_stock_v_desired_filter_never_blinds_mpc_during_braking():
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15)
  planner = StockLongitudinalPlanner(cp, init_v=0.0, mpc=mpc, params=NS(get_int=lambda _k: 120))
  planner.v_desired_filter.x = 0.0
  planner.output_a_target = -0.80
  sm = _make_sm(
    v_ego=1.5, a_ego=-0.20, v_cruise=60.0,
    lead0=_fake_radar_lead(status=True, d_rel=3.5, v_lead=0.0, a_lead=0.0),
    model_v2=_fake_model_v2(v_x=1.5, action_accel=-0.5),
  )
  planner.update(sm)
  assert planner.mpc.x0[1] >= 1.5 - 1e-6
  assert planner.v_desired_filter.x >= 1.25 - 1e-6


def test_stock_should_stop_far_rolling_lead_and_close_e2e_stop():
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import stock_should_stop

  # Far rolling lead (000001bf seg 5: d=6.9m, v=1.8 kph, vl=1.8 kph) must NOT latch stop early
  far_rolling = _fake_radar_lead(status=True, d_rel=6.9, v_lead=0.5)
  assert stock_should_stop(0.49, -0.19, v_ego_stopping=0.5, radar_lead=far_rolling) is False

  # Far stopped lead at genuine standstill still latches
  far_stopped = _fake_radar_lead(status=True, d_rel=6.9, v_lead=0.1)
  assert stock_should_stop(0.25, -0.19, v_ego_stopping=0.5, radar_lead=far_stopped) is True

  # No-lead Hyundai vEgoStopping=0.5 is capped to <= 0.35 so rolling at 0.45 m/s does not latch stop
  assert stock_should_stop(0.45, -0.10, v_ego_stopping=0.5, radar_lead=None) is False
  assert stock_should_stop(0.32, -0.10, v_ego_stopping=0.5, radar_lead=None) is True

  # Close stopped lead with winning e2e decel sets planner.output_should_stop via final_should_stop
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15, vEgoStopping=0.5)
  planner = StockLongitudinalPlanner(cp, init_v=0.60, mpc=mpc, params=NS(get_int=lambda _k: 120))
  sm_close = _make_sm(
    v_ego=0.60, a_ego=-0.20, v_cruise=60.0,
    lead0=_fake_radar_lead(status=True, d_rel=1.9, v_lead=0.0, a_lead=0.0),
    model_v2=_fake_model_v2(v_x=0.60, action_accel=-0.58, should_stop=False),
  )
  planner.update(sm_close)
  assert planner.output_should_stop is True


def test_stock_comfort_shaper_no_urban_downhill_brake_lag_or_downhill_flare():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  sh = StockComfortShaper(dt=0.05)
  # 1) Urban braking at v=20 kph, d=9m: zero downward jerk lag (drops straight to -1.00 from +0.50)
  sh.reset(0.50)
  r_urb = sh.shape(
    a_raw=-1.00, v_ego=20.0 / 3.6, pitch=0.0,
    lead_status=True, lead_radar=True, d_rel=9.0, v_rel=-1.5, v_lead=14.6 / 3.6, a_lead=-1.0,
  )
  assert r_urb.a_target == pytest.approx(-1.00)

  # 2) Downhill braking at pitch=-0.05 (even above 45 kph): zero downward jerk lag
  sh.reset(0.40)
  r_dh = sh.shape(
    a_raw=-1.10, v_ego=15.0, pitch=-0.05,
    lead_status=True, lead_radar=True, d_rel=25.0, v_rel=-2.0, v_lead=13.0, a_lead=-0.8,
  )
  assert r_dh.a_target == pytest.approx(-1.10)

  # 3) Downhill near stop (pitch=-0.05): limousine flare MUST be disabled
  sh.reset(-0.90)
  r_no_flare = sh.shape(
    a_raw=-0.90, v_ego=1.5, pitch=-0.05,
    lead_status=True, lead_radar=True, d_rel=7.5, v_rel=-0.5, v_lead=1.0, a_lead=0.0,
  )
  assert r_no_flare.stop_flared is False
  assert r_no_flare.a_target == pytest.approx(-0.90)

  # 4) Close bumper gap (d=3.4m < 3.8m): limousine flare disabled
  sh.reset(-0.90)
  r_close_no_flare = sh.shape(
    a_raw=-0.90, v_ego=1.5, pitch=0.0,
    lead_status=True, lead_radar=True, d_rel=3.4, v_rel=-0.5, v_lead=1.0, a_lead=0.0,
  )
  assert r_close_no_flare.stop_flared is False


def test_stock_op10_20261224_low_speed_lead_anticipation_limo_flare_and_vmpc():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # 1) Low-speed (18 kph) lead-decel anticipation pulls a_raw=0.0 below -0.25
  sh_low = StockComfortShaper(dt=0.05)
  for _ in range(12):
    r_low = sh_low.shape(
      a_raw=0.0, v_ego=18.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=12.0, v_rel=-0.8, v_lead=18.0 / 3.6 - 0.8, a_lead=-1.4, t_follow=1.15, stop_dist=5.0,
    )
  assert r_low.lead_anticipated is True
  assert r_low.a_target < -0.25

  # 2) Stopped-lead early kinematic approach (35 kph, v_lead=0.2, v_rel=-9.5, d=42m) pulls a_raw=0.20 below -0.50
  sh_kin = StockComfortShaper(dt=0.05)
  for _ in range(25):
    r_kin = sh_kin.shape(
      a_raw=0.20, v_ego=35.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=42.0, v_rel=-9.5, v_lead=0.2, a_lead=0.0, t_follow=1.25, stop_dist=5.5,
    )
  assert r_kin.lead_anticipated is True
  assert r_kin.a_target < -0.50

  # 3) Real stop-distance limousine flare (d=4.6m, v=1.2 m/s, pitch=0.0, a_raw=-0.95)
  sh_flr = StockComfortShaper(dt=0.05)
  sh_flr.reset(-0.95)
  r_flr = sh_flr.shape(
    a_raw=-0.95, v_ego=1.2, pitch=0.0, lead_status=True, lead_radar=True,
    d_rel=4.6, v_rel=-0.6, v_lead=0.6, a_lead=0.0,
  )
  assert r_flr.stop_flared is True
  assert r_flr.a_target > -0.95

  # 4) Planner uses live v_ego for MPC when output_a_target > 0.0 and lead is closing/braking
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15)
  planner = StockLongitudinalPlanner(cp, init_v=0.0, mpc=mpc, params=NS(get_int=lambda _k: 120))
  planner.v_desired_filter.x = 2.0
  planner.output_a_target = 0.40
  sm_closing = _make_sm(
    v_ego=5.0, a_ego=0.30, v_cruise=60.0,
    lead0=NS(status=True, radar=True, yRel=0.0, dRel=15.0, vLead=3.5, vRel=-1.5, aLeadK=0.0, aLeadTau=1.5, modelProb=0.9),
    model_v2=_fake_model_v2(v_x=5.0, action_accel=0.2),
  )
  planner.update(sm_closing)
  assert planner.mpc.x0[1] >= 5.0 - 1e-6
