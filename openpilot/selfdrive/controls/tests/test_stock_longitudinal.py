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

  # Close stopped lead delays stop latch to <= 0.24 m/s (avoids 1.3..2.0 kph StopReq clunk),
  # while bumper-close stopped lead (<= 2.8m) latches early at < 0.90 m/s (seg 15).
  assert stock_should_stop(0.22, -0.25, v_ego_stopping=0.3, radar_lead=stopped_lead) is True
  assert stock_should_stop(0.35, -0.25, v_ego_stopping=0.3, radar_lead=stopped_lead) is False
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=stopped_lead) is False
  bumper_stopped_lead = _fake_radar_lead(status=True, d_rel=2.5, v_lead=0.2)
  assert stock_should_stop(0.58, -0.25, v_ego_stopping=0.3, radar_lead=bumper_stopped_lead) is True
  assert stock_should_stop(0.85, -0.25, v_ego_stopping=0.3, radar_lead=bumper_stopped_lead) is True
  assert stock_should_stop(0.95, -0.25, v_ego_stopping=0.3, radar_lead=bumper_stopped_lead) is False
  # Moving lead, positive accel target, or far lead at rolling speed must not trigger early stop
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=moving_lead) is False
  assert stock_should_stop(0.65, 0.15, v_ego_stopping=0.3, radar_lead=stopped_lead) is False
  assert stock_should_stop(0.65, -0.25, v_ego_stopping=0.3, radar_lead=far_lead) is False
  # Standard fallback below v_ego_stopping (clamped to <= 0.26) still applies without lead
  assert stock_should_stop(0.22, -0.1, v_ego_stopping=0.3, radar_lead=None) is True
  assert stock_should_stop(0.30, -0.1, v_ego_stopping=0.3, radar_lead=None) is False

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

  # Highway flat speed (>= 15 m/s, pitch=0) stays pure feedforward (kp=0, ki=0, dh_ff=0)
  lc_hw = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_hw, _, _ = lc_hw.update(True, _make_cs(16.7, 0.20), _make_plan(-0.80), [-3.5, 2.0], 0.0, empty_rs, pitch=0.0)
  assert out_hw == pytest.approx(-0.80, abs=1e-6)

  # Highway downhill braking (pitch=-0.06) adds gentle gravity compensation while flat stays pure FF
  out_hw_dh, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, _make_cs(16.7, -0.80), _make_plan(-0.80), [-3.5, 2.0], 0.0, empty_rs, pitch=-0.06,
  )
  assert out_hw_dh < -0.95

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

  # (e) Low-speed 5..35 kph shift-deadband accel feedforward without integral windup
  lc_acc_ff = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  for _ in range(25):
    out_acc_ff, _, _ = lc_acc_ff.update(True, _make_cs(2.5, 0.10), _make_plan(0.40), [-3.5, 2.0], 0.0, empty_rs)
  assert 0.54 <= out_acc_ff <= 0.62
  assert lc_acc_ff.pid.i == 0.0

  # (f) Uphill grade accel FF lifts low-speed acceleration without integral windup
  lc_uh_ff = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  out_uh_ff, _, _ = lc_uh_ff.update(True, _make_cs(4.0, 0.10), _make_plan(0.40), [-3.5, 2.0], 0.0, empty_rs, pitch=0.04)
  out_flat_ff, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, _make_cs(4.0, 0.10), _make_plan(0.40), [-3.5, 2.0], 0.0, empty_rs, pitch=0.0,
  )
  assert out_uh_ff > out_flat_ff + 0.08
  assert lc_uh_ff.pid.i == 0.0

  # (g) Uphill creep braking FF is attenuated to avoid harsh uphill stop decel
  out_up_creep, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, _make_cs(0.8, -0.40), _make_plan(-0.40), [-3.5, 2.0], 0.0, empty_rs, pitch=0.04,
  )
  assert out_up_creep > out_creep + 0.05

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
  assert max(outs) <= 1.35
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
  assert max(outs) <= 1.35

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
  assert max(outs) <= 1.35 + 1e-6
  assert outs[10] >= 0.45

  # 4) Speed-aware T_FOLLOW & STOP_DISTANCE balance urban crawl & downhill margin while keeping >= 50 kph unchanged
  from openpilot.selfdrive.controls.lib.stock_long_mpc import get_STOP_DISTANCE
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive, v_ego=2.0) == pytest.approx(0.95)
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive, v_ego=14.0) == pytest.approx(1.05)
  assert get_T_FOLLOW(log.LongitudinalPersonality.standard, v_ego=2.0) == pytest.approx(1.12)
  assert get_T_FOLLOW(log.LongitudinalPersonality.standard, v_ego=14.0) == pytest.approx(1.30)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=0.0) == pytest.approx(3.5)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.standard, v_ego=0.0) == pytest.approx(3.8)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.relaxed, v_ego=0.0) == pytest.approx(4.6)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=14.0) == pytest.approx(6.0)
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.aggressive, v_ego=0.0, pitch=-0.06) > 4.0
  assert get_STOP_DISTANCE(log.LongitudinalPersonality.standard, v_ego=0.0, pitch=-0.06) > 4.3
  assert get_T_FOLLOW(log.LongitudinalPersonality.aggressive) == pytest.approx(1.05)

  # 5) stock_should_stop releases departing lead (>= 0.55 m/s) while holding stopped lead below 0.24 m/s
  assert stock_should_stop(0.20, -0.25, v_ego_stopping=0.3, radar_lead=_fake_radar_lead(status=True, d_rel=3.8, v_lead=0.7)) is False
  assert stock_should_stop(0.20, -0.25, v_ego_stopping=0.3, radar_lead=_fake_radar_lead(status=True, d_rel=3.8, v_lead=0.2)) is True
  assert stock_should_stop(0.35, -0.25, v_ego_stopping=0.3, radar_lead=_fake_radar_lead(status=True, d_rel=3.8, v_lead=0.2)) is False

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

  # Far stopped lead at genuine standstill (< 0.24 m/s) still latches
  far_stopped = _fake_radar_lead(status=True, d_rel=6.9, v_lead=0.1)
  assert stock_should_stop(0.20, -0.19, v_ego_stopping=0.5, radar_lead=far_stopped) is True

  # No-lead Hyundai vEgoStopping=0.5 is capped to <= 0.26 so rolling at 0.35 m/s does not latch stop
  assert stock_should_stop(0.35, -0.10, v_ego_stopping=0.5, radar_lead=None) is False
  assert stock_should_stop(0.22, -0.10, v_ego_stopping=0.5, radar_lead=None) is True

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

  # 4) Close bumper gap (d=3.2m < 3.4m): limousine flare disabled
  sh.reset(-0.90)
  r_close_no_flare = sh.shape(
    a_raw=-0.90, v_ego=1.5, pitch=0.0,
    lead_status=True, lead_radar=True, d_rel=3.2, v_rel=-0.5, v_lead=1.0, a_lead=0.0,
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


def test_stock_op10_track_a_e2e_stop_gate_lead_age_vision_and_closing_guard():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # 1) e2eStop=True is gated at v=0.45 m/s when d_rel=4.6m (must not latch StopReq early)
  solver = FakeAcadosSolver()
  mpc = StockLongitudinalMpc(solver=solver)
  cp = car.CarParams.new_message(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.15, vEgoStopping=0.5)
  planner = StockLongitudinalPlanner(cp, init_v=0.45, mpc=mpc, params=NS(get_int=lambda _k: 0))
  sm_gate = _make_sm(
    v_ego=0.45, a_ego=-0.20, v_cruise=50.0,
    lead0=NS(status=True, radar=True, yRel=0.0, dRel=4.6, vLead=0.0, vRel=-0.45, aLeadK=0.0, aLeadTau=1.5, modelProb=0.9),
    model_v2=_fake_model_v2(v_x=0.45, action_accel=-0.25, should_stop=True),
  )
  planner.update(sm_gate)
  assert planner.output_should_stop is False
  assert planner.output_a_target_base <= -0.22
  assert planner.output_a_target <= -0.15

  # Bumper-close (d=2.5m) with e2eStop=True still stops immediately for safety
  sm_bumper = _make_sm(
    v_ego=0.45, a_ego=-0.20, v_cruise=50.0,
    lead0=NS(status=True, radar=True, yRel=0.0, dRel=2.5, vLead=0.0, vRel=-0.45, aLeadK=0.0, aLeadTau=1.5, modelProb=0.9),
    model_v2=_fake_model_v2(v_x=0.45, action_accel=-0.25, should_stop=True),
  )
  planner.update(sm_bumper)
  assert planner.output_should_stop is True

  # 2) Pedal-override reset preserves lead_age, and #2 acq_floor never damps braking leads
  sh = StockComfortShaper(dt=0.05)
  for _ in range(20):
    sh.shape(
      a_raw=0.0, v_ego=44.2 / 3.6, lead_status=True, lead_radar=True,
      d_rel=18.0, v_rel=-2.9, v_lead=9.4, a_lead=-1.5,
    )
  age_before = sh.lead_age
  assert age_before >= 0.9
  sh.shape(
    a_raw=-0.50, v_ego=44.2 / 3.6, lead_status=True, lead_radar=True,
    d_rel=18.0, v_rel=-2.9, v_lead=9.4, a_lead=-1.5, reset_state=True, preserve_lead_on_reset=True,
  )
  assert sh.lead_age > age_before
  r_post = sh.shape(
    a_raw=-1.13, v_ego=44.2 / 3.6, lead_status=True, lead_radar=True,
    d_rel=18.0, v_rel=-2.9, v_lead=9.4, a_lead=-1.5,
  )
  # #1 early lead-decel anticipation strengthens braking beyond -1.13; #2 acq_floor must NOT damp it
  assert r_post.a_target <= -1.13

  # Even with fresh lead_age=0, braking lead / fast closing MUST bypass acq_floor
  sh_new = StockComfortShaper(dt=0.05)
  sh_new.reset(0.0)
  r_new = sh_new.shape(
    a_raw=-1.13, v_ego=44.2 / 3.6, lead_status=True, lead_radar=True,
    d_rel=18.0, v_rel=-2.9, v_lead=9.4, a_lead=-1.5,
  )
  assert r_new.a_target <= -1.13

  # 3) High-prob vision-only stopped/slow lead (seg 39: 42 kph, d=52m, v_rel=-8.0) triggers early decel
  sh_vis = StockComfortShaper(dt=0.05)
  sh_vis.reset(0.0)
  r_vis = sh_vis.shape(
    a_raw=-0.20, v_ego=42.0 / 3.6, lead_status=True, lead_radar=False, lead_model_prob=0.85,
    d_rel=52.0, v_rel=-8.0, v_lead=2.0, a_lead=-0.4, stop_dist=5.5,
  )
  assert r_vis.lead_anticipated is True
  assert r_vis.a_target <= -0.45

  # 4) Close low-speed closing guard (seg 29: 12 kph, d=7.5m, v_rel=-0.7) prevents coasting
  sh_cls = StockComfortShaper(dt=0.05)
  sh_cls.reset(-0.22)
  r_cls = sh_cls.shape(
    a_raw=-0.22, v_ego=12.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=7.5, v_rel=-0.7, v_lead=2.6, a_lead=-0.1, stop_dist=4.5,
  )
  assert r_cls.a_target <= -0.35

  # 5) Low-speed receding-lead E2E timid-hold floor (seg 44: v=1.3 kph, d=8.5m, v_lead=1.9)
  from openpilot.selfdrive.controls.lib.stock_long_mpc import T_IDXS as T_IDXS_MPC

  class RecedingSolver(FakeAcadosSolver):
    def get(self, idx, key):
      if key == "x":
        t = float(T_IDXS_MPC[min(idx, len(T_IDXS_MPC) - 1)])
        return np.array([idx * 0.5, 1.3 / 3.6 + 0.5 * t, 0.5], dtype=float)
      return np.zeros(1, dtype=float)

  mpc_rec = StockLongitudinalMpc(solver=RecedingSolver())
  planner_rec = StockLongitudinalPlanner(cp, init_v=1.3 / 3.6, init_a=0.25, mpc=mpc_rec, params=NS(get_int=lambda _k: 0))
  sm_rec = _make_sm(
    v_ego=1.3 / 3.6, a_ego=0.0, v_cruise=50.0,
    lead0=NS(status=True, radar=True, yRel=0.0, dRel=8.5, vLead=1.9, vRel=1.54, aLeadK=0.5, aLeadTau=1.5, modelProb=0.9),
    model_v2=_fake_model_v2(v_x=1.3 / 3.6, action_accel=-0.14, should_stop=False),
  )
  planner_rec.update(sm_rec)
  assert planner_rec.output_a_target_base >= 0.25
  assert planner_rec.output_a_target > 0.0
  for _ in range(4):
    planner_rec.update(sm_rec)
  assert planner_rec.output_a_target >= 0.20

  # 6) Low-speed creep accel cap trims 0-6 kph surge and opens 12-35 kph shift band
  sh_cap_hi = StockComfortShaper(dt=0.05)
  sh_cap_hi.reset(1.5)
  r_cap_0 = sh_cap_hi.shape(
    a_raw=1.6, v_ego=1.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=10.0, v_rel=1.5, v_lead=2.0, a_lead=0.5,
  )
  sh_cap_mid = StockComfortShaper(dt=0.05)
  sh_cap_mid.reset(1.5)
  r_cap_22 = sh_cap_mid.shape(
    a_raw=1.6, v_ego=22.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=16.0, v_rel=1.5, v_lead=7.6, a_lead=0.5,
  )
  assert r_cap_0.a_target < 1.15
  assert r_cap_22.a_target > 1.35


def test_stock_traffic_stop_controller_modes_lead_yield_and_highway():
  from openpilot.selfdrive.controls.lib.stock_traffic_stop import (
    StockTrafficStopController,
    TRAFFIC_STATE_GREEN,
    TRAFFIC_STATE_OFF,
    TRAFFIC_STATE_RED,
    XSTATE_E2E_STOP,
    XSTATE_E2E_STOPPED,
  )

  def _make_mv2(v0, v_end, x_end, y_end=0.0, action_accel=-0.5, should_stop=False):
    return NS(
      position=NS(x=[0.0, x_end], y=[0.0, y_end], t=[0.0, 10.0]),
      velocity=NS(x=[v0, v_end]),
      action=NS(desiredAcceleration=action_accel, shouldStop=should_stop),
    )

  def _sm(mv2, traffic_state=0):
    d = {
      "modelV2": mv2,
      "carrotMan": NS(trafficState=traffic_state, desiredSpeed=60.0, atcType=""),
      "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False)),
    }

    class _FakeTSM(dict):
      def __init__(self, data):
        super().__init__(data)
        now_m = time.monotonic()
        self.seen = {k: True for k in data}
        self.alive = {k: True for k in data}
        self.valid = {k: True for k in data}
        self.recv_time = {k: now_m for k in data}

    return _FakeTSM(d)

  # (a) Mode 1: red light decelerates smoothly and holds stopped until gas override (10s suppress)
  ctrl = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    dec = ctrl.update(
      sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6)),
      v_ego=10.0, e2e_accel=-0.6, traffic_light_detect_mode=1,
    )
  assert dec.traffic_state == TRAFFIC_STATE_RED
  assert dec.x_state_override == XSTATE_E2E_STOP
  assert dec.suppress_accel_boost is True
  assert dec.a_cap is not None and dec.a_cap < -0.5

  # Reach standstill -> held in Mode 1 even when model turns green
  dec_stop = ctrl.update(
    sm=_sm(_make_mv2(0.0, 8.0, 120.0, action_accel=0.5)),
    v_ego=0.1, e2e_accel=0.5, standstill=True, traffic_light_detect_mode=1,
  )
  assert dec_stop.x_state_override == XSTATE_E2E_STOPPED
  assert dec_stop.force_should_stop is True
  for _ in range(20):
    dec_hold = ctrl.update(
      sm=_sm(_make_mv2(0.0, 8.0, 120.0, action_accel=0.5)),
      v_ego=0.0, e2e_accel=0.5, standstill=True, traffic_light_detect_mode=1,
    )
  assert dec_hold.force_should_stop is True

  # Gas override clears hold and suppresses for 10s
  dec_gas = ctrl.update(
    sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6)),
    v_ego=0.0, e2e_accel=-0.6, gas_pressed=True, traffic_light_detect_mode=1,
  )
  assert dec_gas.force_should_stop is False
  assert ctrl.gas_suppress_timer == pytest.approx(10.0)

  # (b) Mode 2: red stop -> green auto-resume
  ctrl2 = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    ctrl2.update(
      sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6)),
      v_ego=10.0, e2e_accel=-0.6, traffic_light_detect_mode=2,
    )
  ctrl2.update(
    sm=_sm(_make_mv2(0.0, 0.0, 2.0, action_accel=-0.3)),
    v_ego=0.1, e2e_accel=-0.3, standstill=True, traffic_light_detect_mode=2,
  )
  assert ctrl2.state == "stopped"
  for _ in range(15):
    dec_go = ctrl2.update(
      sm=_sm(_make_mv2(0.0, 9.0, 120.0, action_accel=0.5)),
      v_ego=0.0, e2e_accel=0.5, standstill=True, traffic_light_detect_mode=2,
    )
  assert ctrl2.state == "cruise"
  assert dec_go.traffic_state == TRAFFIC_STATE_GREEN
  assert dec_go.force_should_stop is False

  # (c) Any lead prevents solo stop entry (including d_rel > x_end + 2.0), and closer lead yields active stop
  ctrl3 = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    dec_stopped_lead = ctrl3.update(
      sm=_sm(_make_mv2(4.9, 0.1, 15.5, action_accel=-0.59)),
      v_ego=4.9, e2e_accel=-0.59, lead_status=True, d_rel=19.2, v_lead=0.0, traffic_light_detect_mode=2,
    )
  assert ctrl3.state == "cruise"
  assert dec_stopped_lead.force_should_stop is False
  assert dec_stopped_lead.a_cap is None
  assert dec_stopped_lead.reason == "lead_follow"

  ctrl3_yield = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    ctrl3_yield.update(
      sm=_sm(_make_mv2(10.0, 0.5, 30.0, action_accel=-0.6)),
      v_ego=10.0, e2e_accel=-0.6, lead_status=False, traffic_light_detect_mode=2,
    )
  assert ctrl3_yield.state == "stopping"
  dec_lead = ctrl3_yield.update(
    sm=_sm(_make_mv2(10.0, 0.5, 30.0, action_accel=-0.6)),
    v_ego=10.0, e2e_accel=-0.6, lead_status=True, d_rel=12.0, traffic_light_detect_mode=2,
  )
  assert dec_lead.force_should_stop is False
  assert dec_lead.a_cap is None
  assert dec_lead.reason == "lead_in_stop_range"

  # (g) Protected left-turn hold: model green & straight trafficState=2 stay held; 1->3 releases
  ctrl_lt = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    ctrl_lt.update(
      sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6), traffic_state=1),
      v_ego=10.0, e2e_accel=-0.6, left_blinker=True, traffic_light_detect_mode=2,
    )
  ctrl_lt.update(
    sm=_sm(_make_mv2(0.0, 0.0, 2.0, action_accel=-0.3), traffic_state=1),
    v_ego=0.1, e2e_accel=-0.3, standstill=True, left_blinker=True, traffic_light_detect_mode=2,
  )
  assert ctrl_lt.state == "stopped"
  for _ in range(15):
    dec_lt_hold = ctrl_lt.update(
      sm=_sm(_make_mv2(0.0, 9.0, 120.0, action_accel=0.5), traffic_state=1),
      v_ego=0.0, e2e_accel=0.5, standstill=True, left_blinker=True, traffic_light_detect_mode=2,
    )
  assert ctrl_lt.state == "stopped"
  assert dec_lt_hold.force_should_stop is True
  dec_lt_straight = ctrl_lt.update(
    sm=_sm(_make_mv2(0.0, 9.0, 120.0, action_accel=0.5), traffic_state=2),
    v_ego=0.0, e2e_accel=0.5, standstill=True, left_blinker=True, traffic_light_detect_mode=2,
  )
  assert ctrl_lt.state == "stopped"
  assert dec_lt_straight.force_should_stop is True
  ctrl_lt.update(
    sm=_sm(_make_mv2(0.0, 0.0, 2.0, action_accel=-0.3), traffic_state=1),
    v_ego=0.0, e2e_accel=-0.3, standstill=True, left_blinker=True, traffic_light_detect_mode=2,
  )
  dec_lt_go = ctrl_lt.update(
    sm=_sm(_make_mv2(0.0, 9.0, 120.0, action_accel=0.5), traffic_state=3),
    v_ego=0.0, e2e_accel=0.5, standstill=True, left_blinker=True, traffic_light_detect_mode=2,
  )
  assert ctrl_lt.state == "cruise"
  assert dec_lt_go.traffic_state == TRAFFIC_STATE_GREEN
  assert dec_lt_go.force_should_stop is False

  # (h) Motorway suspension suppresses red stop and resets active stopping
  ctrl_mw = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(6):
    ctrl_mw.update(
      sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6)),
      v_ego=10.0, e2e_accel=-0.6, traffic_light_detect_mode=2,
    )
  assert ctrl_mw.state == "stopping"
  sm_mw = _sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.6))
  sm_mw["carState"] = NS(canValid=True, naviMotorway=True)
  dec_mw = ctrl_mw.update(
    sm=sm_mw, v_ego=10.0, e2e_accel=-0.6, traffic_light_detect_mode=2,
  )
  assert ctrl_mw.state == "cruise"
  assert dec_mw.a_cap is None
  assert dec_mw.force_should_stop is False
  assert dec_mw.reason == "motorway_suspended"

  # (d) Highway (>= 82 kph) and Mode 0 have zero control impact
  ctrl4 = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  for _ in range(10):
    dec_hw = ctrl4.update(
      sm=_sm(_make_mv2(25.0, 0.5, 40.0, action_accel=-0.8)),
      v_ego=25.0, e2e_accel=-0.8, traffic_light_detect_mode=2,
    )
  assert dec_hw.a_cap is None
  assert dec_hw.force_should_stop is False
  assert dec_hw.traffic_state == TRAFFIC_STATE_OFF

  dec_off = ctrl4.update(
    sm=_sm(_make_mv2(10.0, 0.5, 25.0, action_accel=-0.8)),
    v_ego=10.0, e2e_accel=-0.8, traffic_light_detect_mode=0, signal_assist_mode=0,
  )
  assert dec_off.a_cap is None
  assert dec_off.force_should_stop is False

  # (e) Camera SignalStartGuard hold veto mock
  fake_guard_rt = NS(
    read=lambda sm, now=None: ({}, {"now": 1.0, "enabled": True, "valid": True, "drive": True}),
    guard=NS(update=lambda *a, **kw: NS(hold=True, green_confirmed=False)),
    record=lambda *a, **kw: None,
  )
  ctrl5 = StockTrafficStopController(dt=0.05, enable_signal_runtime=False, start_runtime=fake_guard_rt)
  dec_sg = ctrl5.update(
    sm=_sm(_make_mv2(0.0, 8.0, 120.0, action_accel=0.5)),
    v_ego=0.0, e2e_accel=0.5, standstill=True, traffic_light_detect_mode=2, signal_assist_mode=1, now=1.0,
  )
  assert dec_sg.force_should_stop is True
  assert dec_sg.traffic_state == TRAFFIC_STATE_RED
  assert dec_sg.reason == "signal_start_guard_hold"

  # (f) Camera SignalStopPrepare pre-decel mock
  fake_prep_rt = NS(
    read=lambda sm, now=None: ({}, {"now": 1.0, "enabled": True, "valid": True, "drive": True, "actuate": True, "turning": False}),
    prepare=NS(update=lambda *a, **kw: NS(active=True)),
    record_prepare=lambda *a, **kw: None,
  )
  ctrl6 = StockTrafficStopController(dt=0.05, enable_signal_runtime=False, prepare_runtime=fake_prep_rt)
  dec_prep = ctrl6.update(
    sm=_sm(_make_mv2(12.0, 12.0, 120.0, action_accel=0.3)),
    v_ego=12.0, a_ego=0.2, e2e_accel=0.3, traffic_light_detect_mode=2, signal_assist_mode=2, prev_output_a=0.2, now=1.0,
  )
  assert dec_prep.prepare_active is True
  assert dec_prep.suppress_accel_boost is True
  assert dec_prep.a_cap is not None and dec_prep.a_cap < 0.2


def test_close_radar_lead_e2e_premature_stop_guard_and_bypasses():
  class FakeCreepMpc:
    def __init__(self, v_ego):
      self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
      self.t_follow = 1.12
      self.stop_distance = 3.8
      self.desired_distance = 5.0
      self.a_change_cost = 200.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = v_ego + 0.25 * np.asarray(T_IDXS, dtype=float)
      self.a_solution = np.full(N + 1, 0.25)
      self.j_solution = np.zeros(N)

    def set_weights(self, *a, **kw):
      pass

    def set_cur_state(self, *a, **kw):
      pass

    def update(self, *a, **kw):
      pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)

  def _run_case(*, d_rel, v_ego, e2e_a, should_stop, traffic_cap=None):
    planner = StockLongitudinalPlanner(cp, init_v=v_ego, init_a=0.0, mpc=FakeCreepMpc(v_ego), params=params)
    if traffic_cap is not None:
      planner.traffic_stop = NS(
        update=lambda **kw: NS(
          a_cap=traffic_cap, force_should_stop=True, suppress_accel_boost=True,
          traffic_state=1, x_state_override=None,
        )
      )
    lead = NS(status=True, radar=True, dRel=d_rel, vLead=0.0, vRel=-v_ego, aLeadK=0.0, aLeadTau=1.5, modelProb=0.95)
    mv2 = _fake_model_v2(v_x=v_ego, action_accel=e2e_a, should_stop=should_stop)
    sm = _make_sm(v_ego=v_ego, v_cruise=50.0, lead0=lead, model_v2=mv2)
    sm["controlsState"].curvature = 0.0
    sm["carState"].steeringAngleDeg = 0.0
    sm["carState"].leftBlinker = False
    sm["carState"].gasPressed = False
    sm["carState"].brakePressed = False
    planner.update(sm)
    return planner

  # (a) Seg 3 shape: stopped radar lead at 7.7m / 4.6m, timid e2e (-0.11 + shouldStop) must NOT force early stop
  p_77 = _run_case(d_rel=7.7, v_ego=1.1, e2e_a=-0.11, should_stop=True)
  assert p_77.output_should_stop is False
  assert p_77.output_a_target_base > 0.0

  p_46 = _run_case(d_rel=4.6, v_ego=1.1, e2e_a=-0.11, should_stop=True)
  assert p_46.output_should_stop is False
  assert p_46.output_a_target_base > -0.10

  # (b) Hard E2E emergency brake (raw <= -1.0) MUST bypass the guard
  p_emerg = _run_case(d_rel=7.7, v_ego=1.5, e2e_a=-1.5, should_stop=True)
  assert p_emerg.output_a_target_base <= -0.22

  # (c) Active traffic-light stop MUST bypass the guard
  p_tl = _run_case(d_rel=7.7, v_ego=1.5, e2e_a=-0.11, should_stop=True, traffic_cap=-0.8)
  assert p_tl.output_should_stop is True
  assert p_tl.output_a_target_base <= -0.8

  # (d) Already at MPC stop distance (d_rel = 3.9m <= 3.8 + 0.4) -> guard off, E2E stop respected
  p_near = _run_case(d_rel=3.9, v_ego=0.8, e2e_a=-0.11, should_stop=True)
  assert p_near.output_a_target_base <= -0.22


def test_stock_comfort_shaper_continuous_kinematic_and_no_4kph_or_1b_cliff():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # 1) 000001ca--9 t=587.11 shape: v=4.19 kph, d=5.01m, stop_dist=4.2m -> d_gap=0.81m, v_rel=-0.60
  # Must NOT slam from +0.01 to -1.20 in 1 frame!
  sh = StockComfortShaper(dt=0.05)
  sh.reset(-0.08)
  r = sh.shape(
    a_raw=0.01, v_ego=4.19 / 3.6, lead_status=True, lead_radar=True,
    d_rel=5.01, v_rel=-0.60, v_lead=0.56, a_lead=0.0, stop_dist=4.2,
  )
  assert r.a_target > -0.35

  # 2) 000001ca--0 t=44.67->44.96 shape: 1b entry must NOT slam from -0.33 to -1.35 in 1 frame
  sh1b = StockComfortShaper(dt=0.05)
  sh1b.reset(-0.33)
  r1b = sh1b.shape(
    a_raw=-0.33, v_ego=25.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=18.0, v_rel=-4.5, v_lead=0.0, a_lead=0.0, stop_dist=4.5,
  )
  assert r1b.a_target > -0.75


def test_stock_should_stop_hysteresis_prevents_2p8m_chatter():
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import stock_should_stop

  lead_edge = _fake_radar_lead(status=True, d_rel=2.95, v_lead=0.1)
  assert stock_should_stop(0.45, -0.10, radar_lead=lead_edge, prev_should_stop=False) is False
  assert stock_should_stop(0.45, -0.10, radar_lead=lead_edge, prev_should_stop=True) is True
  # Releases cleanly on distance > 3.2 (above slow-creep hold), departing lead >= 0.65, or accel >= 0.15
  assert stock_should_stop(0.45, -0.10, radar_lead=_fake_radar_lead(status=True, d_rel=3.25, v_lead=0.1), prev_should_stop=True) is False
  assert stock_should_stop(0.45, -0.10, radar_lead=_fake_radar_lead(status=True, d_rel=2.95, v_lead=0.66), prev_should_stop=True) is False
  assert stock_should_stop(0.45, 0.16, radar_lead=lead_edge, prev_should_stop=True) is False
  # Near-standstill hold (0.30 < 0.35) also stays latched at 3.25m behind a stopped lead
  assert stock_should_stop(0.30, -0.10, radar_lead=_fake_radar_lead(status=True, d_rel=3.25, v_lead=0.1), prev_should_stop=True) is True


def test_stock_traffic_stop_mode0_start_guard_release_and_now_passthrough():
  from openpilot.selfdrive.controls.lib.stock_traffic_stop import StockTrafficStopController

  seen_nows = {"start": [], "prep": []}
  hold_flag = {"v": True}

  def _read_start(sm, now=None):
    seen_nows["start"].append(now)
    return {}, {"now": 1.0, "enabled": True, "valid": True, "drive": True}

  def _read_prep(sm, now=None):
    seen_nows["prep"].append(now)
    return {}, {"now": 1.0, "enabled": True, "valid": True, "drive": True, "actuate": False, "turning": False}

  fake_start = NS(read=_read_start, guard=NS(update=lambda *a, **kw: NS(hold=hold_flag["v"], green_confirmed=False)), record=lambda *a, **kw: None)
  fake_prep = NS(read=_read_prep, prepare=NS(update=lambda *a, **kw: NS(active=False)), record_prepare=lambda *a, **kw: None)
  ctrl = StockTrafficStopController(dt=0.05, enable_signal_runtime=False, start_runtime=fake_start, prepare_runtime=fake_prep)

  class _SM(dict):
    def __init__(self, d):
      super().__init__(d)
      self.seen = {k: True for k in d}
      self.alive = {k: True for k in d}
      self.valid = {k: True for k in d}
      self.recv_time = {k: time.monotonic() for k in d}

  sm = _SM({
    "modelV2": _fake_model_v2(v_x=0.0, plan_end_x=10.0),
    "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False)),
  })

  # High 1: mode 0 + assist 1 holds while start_hold=True, then releases cleanly when start_hold=False
  d1 = ctrl.update(sm=sm, v_ego=0.0, e2e_accel=0.0, standstill=True, traffic_light_detect_mode=0, signal_assist_mode=1)
  assert ctrl.state == "stopped" and d1.force_should_stop is True
  hold_flag["v"] = False
  d2 = ctrl.update(sm=sm, v_ego=0.0, e2e_accel=0.0, standstill=True, traffic_light_detect_mode=0, signal_assist_mode=1)
  assert ctrl.state == "cruise" and d2.force_should_stop is False and d2.reason == "start_guard_released"

  # High 2: now=None is passed through verbatim (not pre-captured float)
  assert seen_nows["start"] == [None, None]
  ctrl.update(sm=sm, v_ego=8.0, e2e_accel=0.2, standstill=False, traffic_light_detect_mode=2, signal_assist_mode=2)
  assert seen_nows["prep"] == [None]


def test_close_radar_creep_gap_upper_bound_8p5m():
  class FakeCreepMpc:
    def __init__(self, v_ego):
      self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
      self.t_follow = 1.12
      self.stop_distance = 3.8
      self.desired_distance = 5.0
      self.a_change_cost = 200.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = v_ego + 0.25 * np.asarray(T_IDXS, dtype=float)
      self.a_solution = np.full(N + 1, 0.25)
      self.j_solution = np.zeros(N)
    def set_weights(self, *a, **kw): pass
    def set_cur_state(self, *a, **kw): pass
    def update(self, *a, **kw): pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)
  planner = StockLongitudinalPlanner(cp, init_v=1.1, init_a=0.0, mpc=FakeCreepMpc(1.1), params=params)
  lead = NS(status=True, radar=True, dRel=9.5, vLead=0.0, vRel=-1.1, aLeadK=0.0, aLeadTau=1.5, modelProb=0.95)
  mv2 = _fake_model_v2(v_x=1.1, action_accel=-0.11, should_stop=True)
  sm = _make_sm(v_ego=1.1, v_cruise=50.0, lead0=lead, model_v2=mv2)
  sm["controlsState"].curvature = 0.0
  sm["carState"].steeringAngleDeg = 0.0
  sm["carState"].leftBlinker = False
  sm["carState"].gasPressed = False
  sm["carState"].brakePressed = False
  planner.update(sm)
  # At 9.5m (>= 8.5m), close_radar_creep_gap must NOT lift E2E stop deceleration
  assert planner.output_a_target_base <= -0.22


def test_uphill_ff_deduplicated_and_pid_i_smooth_taper():
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl

  cp_hyundai = NS(
    brand="hyundai", flags=0, openpilotLongitudinalControl=True,
    longitudinalTuning=NS(kpBP=[0.0], kpV=[1.0], kiBP=[0.0], kiV=[0.0], kf=1.0),
    stopAccel=-2.0, stoppingDecelRate=0.8, vEgoStarting=0.1,
  )
  empty_rs = NS(leadOne=NS(status=False), leadTwo=NS(status=False))
  lc = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc.pid.i = -0.20
  cs = NS(vEgo=5.6, aEgo=-0.50, brakePressed=False, gasPressed=False, standstill=False,
          carrotCruise=0, softHoldActive=0, cruiseState=NS(standstill=False), vCruise=100.0)
  plan = NS(aTarget=-0.50, vTargetNow=0.0, jTargetNow=0.0, shouldStop=False,
            longitudinalPlanSource="lead0", fcw=False, cruiseTarget=100.0,
            cruiseCoastingTarget=0.0, cruiseCoastingPercent=0)
  lc.update(True, cs, plan, [-3.5, 2.0], 0.0, empty_rs, pitch=0.0)
  # At v=5.6 (midpoint of 5.2..6.0), pid.i is smoothly tapered rather than held at -0.20 or snapped to 0.0
  assert -0.15 < lc.pid.i < -0.05

  # At v=2.0 m/s uphill, LongControl uh_ff is 0.0 (handled solely by StockComfortShaper Step 3b)
  lc_up = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  cs_up = NS(vEgo=2.0, aEgo=0.10, brakePressed=False, gasPressed=False, standstill=False,
             carrotCruise=0, softHoldActive=0, cruiseState=NS(standstill=False), vCruise=100.0)
  plan_up = NS(aTarget=0.40, vTargetNow=0.0, jTargetNow=0.0, shouldStop=False,
               longitudinalPlanSource="lead0", fcw=False, cruiseTarget=100.0,
               cruiseCoastingTarget=0.0, cruiseCoastingPercent=0)
  out_up, _, _ = lc_up.update(True, cs_up, plan_up, [-3.5, 2.0], 0.0, empty_rs, pitch=0.06)
  out_fl, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, cs_up, plan_up, [-3.5, 2.0], 0.0, empty_rs, pitch=0.0,
  )
  assert out_up == pytest.approx(out_fl, abs=1e-6)


def test_departing_radar_lead_releases_sticky_e2e_should_stop_and_low_speed_recede_catchup():
  class FakeDepartMpc:
    def __init__(self, v_ego, a_sol=0.45):
      self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
      self.t_follow = 1.12
      self.stop_distance = 3.8
      self.desired_distance = 5.0
      self.a_change_cost = 200.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = v_ego + a_sol * np.asarray(T_IDXS, dtype=float)
      self.a_solution = np.full(N + 1, a_sol)
      self.j_solution = np.zeros(N)

    def set_weights(self, *a, **kw):
      pass

    def set_cur_state(self, *a, **kw):
      pass

    def update(self, *a, **kw):
      pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)

  def _run(*, v_ego, d_rel, v_lead, a_lead, e2e_a, should_stop, mpc_a=0.45, traffic_cap=None, force_stop=False, ticks=1):
    planner = StockLongitudinalPlanner(cp, init_v=v_ego, init_a=0.0, mpc=FakeDepartMpc(v_ego, a_sol=mpc_a), params=params)
    if traffic_cap is not None or force_stop:
      planner.traffic_stop = NS(
        update=lambda **kw: NS(
          a_cap=traffic_cap, force_should_stop=force_stop, suppress_accel_boost=True,
          traffic_state=1, x_state_override=None,
        )
      )
    lead = NS(status=True, radar=True, dRel=d_rel, vLead=v_lead, vRel=v_lead - v_ego, aLeadK=a_lead, aLeadTau=1.5, modelProb=0.95)
    mv2 = _fake_model_v2(v_x=v_ego, action_accel=e2e_a, should_stop=should_stop)
    sm = _make_sm(v_ego=v_ego, v_cruise=50.0, lead0=lead, model_v2=mv2)
    sm["controlsState"].curvature = 0.0
    sm["carState"].steeringAngleDeg = 0.0
    sm["carState"].leftBlinker = False
    sm["carState"].gasPressed = False
    sm["carState"].brakePressed = False
    for _ in range(ticks):
      planner.update(sm)
    return planner

  # 1d2--27 shape: stopped ego, confirmed radar lead pulls away (vLead=1.0..1.7, d=3.4..15.6m), sticky E2E shouldStop=True
  # (stepped 6 ticks = 0.30s so a_cruise ramps smoothly from 0 at 1.6 m/s^3)
  p_34 = _run(v_ego=0.0, d_rel=3.4, v_lead=1.0, a_lead=0.40, e2e_a=0.08, should_stop=True, ticks=6)
  assert p_34.output_should_stop is False
  assert p_34.output_a_target_base >= 0.25

  p_10 = _run(v_ego=0.0, d_rel=10.1, v_lead=1.5, a_lead=0.0, e2e_a=0.10, should_stop=True, ticks=6)
  assert p_10.output_should_stop is False
  assert p_10.output_a_target_base >= 0.40

  # 1d2--27 t=1672.95 brief radar derivative dip (aLead=-0.41 while d=5.3m, vLead=1.3m/s) still departs
  p_dip = _run(v_ego=0.0, d_rel=5.3, v_lead=1.3, a_lead=-0.41, e2e_a=0.09, should_stop=True, ticks=6)
  assert p_dip.output_should_stop is False
  assert p_dip.output_a_target_base >= 0.28

  # 1d1--31 shape: low-speed receding catch-up (v=2.0 m/s, d=6.9m, vLead=2.8, timid E2E +0.05)
  p_recede = _run(v_ego=2.0, d_rel=6.9, v_lead=2.8, a_lead=0.25, e2e_a=0.05, should_stop=False, mpc_a=0.60, ticks=6)
  assert p_recede.output_a_target_base >= 0.35

  # Safety bypasses: active red-light hold, E2E emergency brake, and close re-braking lead
  p_tl = _run(v_ego=0.0, d_rel=8.0, v_lead=1.5, a_lead=0.5, e2e_a=0.08, should_stop=True, traffic_cap=0.0, force_stop=True, ticks=6)
  assert p_tl.output_should_stop is True
  assert p_tl.output_a_target_base <= 0.0

  p_emerg = _run(v_ego=0.0, d_rel=8.0, v_lead=1.5, a_lead=0.5, e2e_a=-1.2, should_stop=True, ticks=6)
  assert p_emerg.output_should_stop is True
  assert p_emerg.output_a_target_base <= -0.8

  p_rebrk = _run(v_ego=0.0, d_rel=3.6, v_lead=0.6, a_lead=-0.8, e2e_a=0.05, should_stop=True, ticks=6)
  assert p_rebrk.output_should_stop is True


def test_stock_comfort_shaper_accel_drop_throttle_cut_and_low_speed_decel_prep():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # 1d1--29 / 1d2--11 shape: lead accelerates (+0.85), then abruptly drops accel to 0.0 -> -0.45
  sh = StockComfortShaper(dt=0.05)
  for _ in range(12):
    r_acc = sh.shape(
      a_raw=0.50, v_ego=16.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=10.0, v_rel=0.25, v_lead=16.9 / 3.6, a_lead=0.85,
      t_follow=1.12, stop_dist=3.8,
    )
  assert r_acc.a_target > 0.35

  # Lead stops accelerating (a_lead drops to 0.0, slight closing v_rel=-0.15) -> throttle cut within 8 ticks (0.40s)
  r_cut = None
  for _ in range(8):
    r_cut = sh.shape(
      a_raw=0.45, v_ego=17.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=10.0, v_rel=-0.15, v_lead=16.5 / 3.6, a_lead=0.0,
      t_follow=1.12, stop_dist=3.8,
    )
  assert r_cut.lead_anticipated is True
  assert r_cut.a_target < 0.12

  # Lead enters light-moderate braking (a_lead=-0.45, v_rel=-0.8) -> smooth decel prep <= -0.35
  r_dec = None
  for _ in range(6):
    r_dec = sh.shape(
      a_raw=0.20, v_ego=17.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=9.5, v_rel=-0.80, v_lead=14.1 / 3.6, a_lead=-0.45,
      t_follow=1.12, stop_dist=3.8,
    )
  assert r_dec.lead_anticipated is True
  assert r_dec.a_target <= -0.35

  # Non-interference: actively departing lead keeps positive accel unchanged
  sh_dep = StockComfortShaper(dt=0.05)
  sh_dep.reset(0.45)
  for _ in range(6):
    r_dep = sh_dep.shape(
      a_raw=0.50, v_ego=16.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=12.0, v_rel=1.0, v_lead=19.6 / 3.6, a_lead=0.60,
      t_follow=1.12, stop_dist=3.8,
    )
  assert r_dep.lead_anticipated is False
  assert r_dep.a_target >= 0.45

  # Non-interference: far lead with generous headroom keeps positive accel unchanged
  sh_far = StockComfortShaper(dt=0.05)
  sh_far.reset(0.50)
  for _ in range(6):
    sh_far.shape(
      a_raw=0.50, v_ego=16.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=35.0, v_rel=0.0, v_lead=16.0 / 3.6, a_lead=0.85,
      t_follow=1.12, stop_dist=3.8,
    )
  r_far = sh_far.shape(
    a_raw=0.50, v_ego=16.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=35.0, v_rel=-0.15, v_lead=15.5 / 3.6, a_lead=-0.30,
    t_follow=1.12, stop_dist=3.8,
  )
  assert r_far.lead_anticipated is False
  assert r_far.a_target == pytest.approx(0.50)


def test_longcontrol_acc_ff_fades_behind_close_non_accelerating_lead():
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl

  cp_hyundai = NS(
    brand="hyundai", flags=0, openpilotLongitudinalControl=True,
    longitudinalTuning=NS(kpBP=[0.0], kpV=[1.0], kiBP=[0.0], kiV=[0.0], kf=1.0),
    stopAccel=-2.0, stoppingDecelRate=0.8, vEgoStarting=0.1,
  )
  cs = NS(vEgo=4.0, aEgo=0.20, brakePressed=False, gasPressed=False, standstill=False,
          carrotCruise=0, softHoldActive=0, cruiseState=NS(standstill=False), vCruise=100.0)
  plan = NS(aTarget=0.45, vTargetNow=4.0, jTargetNow=0.0, shouldStop=False,
            longitudinalPlanSource="lead0", fcw=False, cruiseTarget=100.0,
            cruiseCoastingTarget=0.0, cruiseCoastingPercent=0)

  # No lead -> full acc_ff (> +0.14)
  rs_none = NS(leadOne=NS(status=False), leadTwo=NS(status=False))
  out_none, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, cs, plan, [-3.5, 2.0], 0.0, rs_none, pitch=0.0,
  )
  assert out_none > 0.45 + 0.14

  # Close accelerating lead (d=9m, aLeadK=+0.5, vRel=+0.6) -> full acc_ff (> +0.14)
  rs_acc = NS(leadOne=NS(status=True, dRel=9.0, vRel=0.6, aLeadK=0.5), leadTwo=NS(status=False))
  out_acc, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, cs, plan, [-3.5, 2.0], 0.0, rs_acc, pitch=0.0,
  )
  assert out_acc > 0.45 + 0.14

  # Close non-accelerating/braking lead (d=9m, aLeadK=-0.3, vRel=-0.3) -> acc_ff faded to 0
  rs_dec = NS(leadOne=NS(status=True, dRel=9.0, vRel=-0.3, aLeadK=-0.3), leadTwo=NS(status=False))
  out_dec, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(
    True, cs, plan, [-3.5, 2.0], 0.0, rs_dec, pitch=0.0,
  )
  assert out_dec == pytest.approx(0.45, abs=1e-6)


def test_departure_works_inside_hda_camera_zone_and_launch_catchup():
  class FakeSlowMpc:
    def __init__(self, v_ego, a_sol=0.25):
      self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
      self.t_follow = 1.05
      self.stop_distance = 3.5
      self.desired_distance = 5.0
      self.a_change_cost = 200.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = v_ego + a_sol * np.asarray(T_IDXS, dtype=float)
      self.a_solution = np.full(N + 1, a_sol)
      self.j_solution = np.zeros(N)

    def set_weights(self, *a, **kw): pass
    def set_cur_state(self, *a, **kw): pass
    def update(self, *a, **kw): pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)

  def _run(*, v_ego, v_cruise=90.0, d_rel=7.5, v_lead=1.5, a_lead=1.0, e2e_a=0.85,
           should_stop=True, mpc_a=0.25, desired_src="hda", desired_speed=76.0,
           traffic_cap=None, force_stop=False, ticks=8):
    planner = StockLongitudinalPlanner(cp, init_v=v_ego, init_a=0.0, mpc=FakeSlowMpc(v_ego, a_sol=mpc_a), params=params)
    if traffic_cap is not None or force_stop:
      planner.traffic_stop = NS(
        update=lambda **kw: NS(
          a_cap=traffic_cap, force_should_stop=force_stop, suppress_accel_boost=True,
          traffic_state=1, x_state_override=None,
        )
      )
    lead = NS(status=True, radar=True, dRel=d_rel, vLead=v_lead, vRel=v_lead - v_ego, aLeadK=a_lead, aLeadTau=1.5, modelProb=0.95)
    mv2 = _fake_model_v2(v_x=v_ego, action_accel=e2e_a, should_stop=should_stop)
    sm = _make_sm(v_ego=v_ego, v_cruise=v_cruise, lead0=lead, model_v2=mv2)
    sm["controlsState"].curvature = 0.0
    sm["carState"].steeringAngleDeg = 0.0
    sm["carState"].leftBlinker = False
    sm["carState"].gasPressed = False
    sm["carState"].brakePressed = False
    sm["carrotMan"] = NS(desiredSource=desired_src, desiredSpeed=desired_speed, atcType="")
    for _ in range(ticks):
      planner.update(sm)
    return planner

  # 1d6--21 regression: stopped at 0 kph inside 76 kph HDA camera zone must still release & launch
  p_hda = _run(v_ego=0.0, v_cruise=90.0, desired_src="hda", desired_speed=76.0,
               d_rel=7.5, v_lead=1.5, a_lead=0.5, e2e_a=0.10, should_stop=True, mpc_a=0.55)
  assert p_hda.output_should_stop is False
  assert p_hda.output_a_target_base >= 0.40

  # 1d4--38 regression: launch_catchup lifts sluggish MPC (+0.25) when lead actively accelerates away
  p_catch = _run(v_ego=0.5, v_cruise=60.0, desired_src="", desired_speed=0.0,
                 d_rel=4.8, v_lead=1.9, a_lead=1.2, e2e_a=0.85, should_stop=False, mpc_a=0.25)
  assert p_catch.output_a_target_base >= 0.45

  # Safety: never lifts when MPC is braking/holding (<= 0.0), or red light, or lead braking
  p_brk = _run(v_ego=0.5, v_cruise=60.0, desired_src="", desired_speed=0.0,
               d_rel=4.8, v_lead=1.9, a_lead=1.2, e2e_a=0.85, should_stop=False, mpc_a=-0.10)
  assert p_brk.output_a_target_base <= -0.10

  p_tl = _run(v_ego=0.0, v_cruise=90.0, desired_src="hda", desired_speed=76.0,
              d_rel=7.5, v_lead=1.5, a_lead=0.5, e2e_a=0.10, should_stop=True, mpc_a=0.55,
              traffic_cap=0.0, force_stop=True)
  assert p_tl.output_should_stop is True

  p_lead_brk = _run(v_ego=0.5, v_cruise=60.0, desired_src="", desired_speed=0.0,
                    d_rel=4.8, v_lead=1.9, a_lead=-0.4, e2e_a=0.85, should_stop=False, mpc_a=0.25)
  assert p_lead_brk.output_a_target_base <= 0.26

  # Near camera speed cap (v_ego >= v_cruise - 2.5): camera suppression still active
  p_near_cap = _run(v_ego=20.8, v_cruise=21.1 * 3.6, desired_src="hda", desired_speed=76.0,
                    d_rel=7.5, v_lead=22.0, a_lead=0.5, e2e_a=0.85, should_stop=False, mpc_a=0.55)
  assert p_near_cap.output_a_target_base <= 0.56


def test_shaper_depart_catchup_and_high_speed_hard_brake_anticipation():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper

  # Active departure catch-up (v_kph=4.0, v_rel=1.0, a_lead=0.8) ramps faster than baseline
  # while keeping tick-0 gentle S-curve onset (< 0.05) intact.
  sh_onset = StockComfortShaper(dt=0.05)
  sh_onset.reset(0.0)
  r_onset = sh_onset.shape(
    a_raw=1.35, v_ego=4.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=5.5, v_rel=1.0, v_lead=7.6 / 3.6, a_lead=0.80,
    t_follow=1.05, stop_dist=3.5,
  )
  assert r_onset.a_target < 0.05

  sh_dep = StockComfortShaper(dt=0.05)
  sh_dep.reset(0.10)
  sh_base = StockComfortShaper(dt=0.05)
  sh_base.reset(0.10)
  for _ in range(10):
    r_dep = sh_dep.shape(
      a_raw=1.35, v_ego=4.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=5.5, v_rel=1.0, v_lead=7.6 / 3.6, a_lead=0.80,
      t_follow=1.05, stop_dist=3.5,
    )
    r_base = sh_base.shape(
      a_raw=1.35, v_ego=4.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=5.5, v_rel=0.20, v_lead=4.7 / 3.6, a_lead=0.0,
      t_follow=1.05, stop_dist=3.5,
    )
  assert r_dep.a_target > 0.80
  assert r_base.a_target < 0.65
  assert r_dep.a_target > r_base.a_target + 0.25

  # 1d4--20 shape: 87 kph, d=42m (headroom=+10.6m > old 5.0m limit), lead slams a_lead=-2.5 m/s^2 -> anticipates early
  sh_hi = StockComfortShaper(dt=0.05)
  sh_hi.reset(0.0)
  for _ in range(6):
    r_hi = sh_hi.shape(
      a_raw=0.0, v_ego=87.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=42.0, v_rel=-0.50, v_lead=85.2 / 3.6, a_lead=-2.50,
      t_follow=1.05, stop_dist=6.0,
    )
  assert r_hi.lead_anticipated is True
  assert r_hi.a_target < -0.25

  # Non-interference: mild braking (-0.8) at large headroom (+10.6m) stays untouched
  sh_mild = StockComfortShaper(dt=0.05)
  sh_mild.reset(0.0)
  for _ in range(6):
    r_mild = sh_mild.shape(
      a_raw=0.0, v_ego=87.0 / 3.6, lead_status=True, lead_radar=True,
      d_rel=42.0, v_rel=-0.50, v_lead=85.2 / 3.6, a_lead=-0.80,
      t_follow=1.05, stop_dist=6.0,
    )
  assert r_mild.lead_anticipated is False
  assert r_mild.a_target == pytest.approx(0.0, abs=1e-6)

  # Non-interference: freshly acquired lead (lead_age < 0.15s) does not fire fast hard-brake anticipation
  sh_fresh = StockComfortShaper(dt=0.05)
  sh_fresh.reset(0.0)
  r_fresh = sh_fresh.shape(
    a_raw=0.0, v_ego=87.0 / 3.6, lead_status=True, lead_radar=True,
    d_rel=42.0, v_rel=-0.50, v_lead=85.2 / 3.6, a_lead=-2.50,
    t_follow=1.05, stop_dist=6.0,
  )
  assert r_fresh.lead_anticipated is False


def test_longcontrol_rolling_stop_ramp_and_early_launch_acc_ff():
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl

  cp_hyundai = NS(
    brand="hyundai", flags=0, openpilotLongitudinalControl=True,
    longitudinalTuning=NS(kpBP=[0.0], kpV=[1.0], kiBP=[0.0], kiV=[0.0], kf=1.0),
    stopAccel=-2.0, stoppingDecelRate=0.8, vEgoStarting=0.1,
  )

  def _make_cs(v_ego, a_ego=0.0, standstill=False):
    return NS(vEgo=v_ego, aEgo=a_ego, brakePressed=False, gasPressed=False, standstill=standstill,
              carrotCruise=0, softHoldActive=0, cruiseState=NS(standstill=False), vCruise=100.0)

  def _make_plan(a_target, should_stop=False):
    return NS(aTarget=a_target, vTargetNow=0.0, jTargetNow=0.0, shouldStop=should_stop,
              longitudinalPlanSource="lead0", fcw=False, cruiseTarget=100.0,
              cruiseCoastingTarget=0.0, cruiseCoastingPercent=0)

  # 1d6--11 shape: rolling at v=0.5 m/s (1.8 kph, d=2.5m) caps stopping ramp at -0.85 (-0.35 m/s^3)
  lc_roll = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_roll.last_output_accel = -0.60
  rs_25 = NS(leadOne=NS(status=True, dRel=2.5, vRel=-0.5, aLeadK=0.0, radar=True), leadTwo=NS(status=False))
  for _ in range(150):
    out_roll, _, _ = lc_roll.update(True, _make_cs(0.50, -0.30), _make_plan(-0.60, should_stop=True), [-3.5, 2.0], 0.0, rs_25)
  assert out_roll == pytest.approx(-0.85, abs=1e-6)

  # Once stopped (v <= 0.25 or standstill=True), ramps down to full -2.0 hold at -1.0 m/s^3
  for _ in range(130):
    out_hold, _, _ = lc_roll.update(True, _make_cs(0.10, 0.0, standstill=True), _make_plan(-0.60, should_stop=True), [-3.5, 2.0], 0.0, rs_25)
  assert out_hold == pytest.approx(-2.0, abs=1e-6)

  # Close bumper (< 2.2m) rolling caps at -1.25 (-0.65 m/s^3)
  lc_bump = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_bump.last_output_accel = -0.60
  rs_17 = NS(leadOne=NS(status=True, dRel=1.7, vRel=-0.5, aLeadK=0.0, radar=True), leadTwo=NS(status=False))
  for _ in range(150):
    out_bump, _, _ = lc_bump.update(True, _make_cs(0.50, -0.30), _make_plan(-0.60, should_stop=True), [-3.5, 2.0], 0.0, rs_17)
  assert out_bump == pytest.approx(-1.25, abs=1e-6)

  # Stronger existing braking (-1.40) is never unwound
  lc_strong = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  lc_strong.last_output_accel = -1.40
  out_strong, _, _ = lc_strong.update(True, _make_cs(0.50, -1.20), _make_plan(-1.40, should_stop=True), [-3.5, 2.0], 0.0, rs_25)
  assert out_strong == pytest.approx(-1.40, abs=1e-6)

  # Carrot mode (stock_longitudinal_mode=False) remains untouched (ramps using stoppingDecelRate=0.8)
  lc_carrot = LongControl(cp_hyundai, stock_longitudinal_mode=False)
  lc_carrot.last_output_accel = -0.40
  out_carrot, _, _ = lc_carrot.update(True, _make_cs(0.50, -0.30), _make_plan(-0.40, should_stop=True), [-3.5, 2.0], 0.0, rs_25)
  assert out_carrot == pytest.approx(-0.40 - 0.8 * 0.01, abs=1e-6)

  # Early launch acc_ff kicks in at v=1.0 m/s (3.6 kph) + lead launch boost when radar lead pulls away
  lc_launch = LongControl(cp_hyundai, stock_longitudinal_mode=True)
  rs_dep = NS(leadOne=NS(status=True, dRel=4.5, vRel=1.0, aLeadK=0.8, radar=True), leadTwo=NS(status=False))
  out_launch, _, _ = lc_launch.update(True, _make_cs(1.0, 0.10), _make_plan(0.45), [-3.5, 2.0], 0.0, rs_dep)
  assert out_launch > 0.45 + 0.12

  # Standstill (v=0.0) stays pure FF, and v >= 10.5 m/s has zero acc_ff
  rs_none = NS(leadOne=NS(status=False), leadTwo=NS(status=False))
  out_0, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(True, _make_cs(0.0, 0.0, standstill=True), _make_plan(0.45), [-3.5, 2.0], 0.0, rs_none)
  assert out_0 == pytest.approx(0.45, abs=1e-6)
  out_11, _, _ = LongControl(cp_hyundai, stock_longitudinal_mode=True).update(True, _make_cs(11.0, 0.10), _make_plan(0.45), [-3.5, 2.0], 0.0, rs_none)
  assert out_11 == pytest.approx(0.45, abs=1e-6)


def test_long_creep_fixes_flare_step1b_creep_gap_and_traffic_stop():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper
  from openpilot.selfdrive.controls.lib.stock_traffic_stop import StockTrafficStopController, TRAFFIC_STATE_RED

  # Fix A1: 1da--3 shape — traffic_stopping=True disables Step 3 limousine flare at v=8.3 kph, d=13.0m
  sh = StockComfortShaper(dt=0.05)
  sh.reset(-0.82)
  r_tl = sh.shape(
    a_raw=-0.82, v_ego=8.3 / 3.6, pitch=0.0,
    lead_status=True, lead_radar=False, d_rel=13.0, v_rel=-2.0, v_lead=0.2, a_lead=0.0,
    traffic_stopping=True,
  )
  assert r_tl.stop_flared is False
  assert r_tl.a_target == pytest.approx(-0.82, abs=1e-6)

  # Fix A2: 1d8--8 shape — Step 3 disabled above 2.0 m/s / d > 7.5m, still softly flares at v=1.5 m/s, d=6.0m
  sh.reset(-0.81)
  r_far = sh.shape(
    a_raw=-0.81, v_ego=8.0 / 3.6, pitch=0.0,
    lead_status=True, lead_radar=True, d_rel=10.3, v_rel=-2.3, v_lead=0.0, a_lead=0.0,
  )
  assert r_far.stop_flared is False
  assert r_far.a_target == pytest.approx(-0.81, abs=1e-6)

  sh.reset(-0.85)
  r_near = sh.shape(
    a_raw=-0.85, v_ego=1.5, pitch=0.0,
    lead_status=True, lead_radar=True, d_rel=6.0, v_rel=-1.5, v_lead=0.0, a_lead=0.0,
  )
  assert r_near.stop_flared is True
  assert r_near.a_target <= -0.26

  # Fix B1: close_radar_creep_gap must NOT weaken active Scarab braking (-0.75, should_stop=False)
  class FakeSlowMpc:
    def __init__(self, v_ego):
      self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
      self.t_follow = 1.05
      self.stop_distance = 3.8
      self.desired_distance = 5.0
      self.a_change_cost = 200.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = v_ego - 0.30 * np.asarray(T_IDXS, dtype=float)
      self.a_solution = np.full(N + 1, -0.30)
      self.j_solution = np.zeros(N)
    def set_weights(self, *a, **kw): pass
    def set_cur_state(self, *a, **kw): pass
    def update(self, *a, **kw): pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)
  for v_ego in (1.5, 2.2):
    planner = StockLongitudinalPlanner(cp, init_v=v_ego, init_a=-0.6, mpc=FakeSlowMpc(v_ego), params=params)
    lead = NS(status=True, radar=True, dRel=7.7, vLead=0.0, vRel=-v_ego, aLeadK=0.0, aLeadTau=1.5, modelProb=0.95)
    mv2 = _fake_model_v2(v_x=v_ego, action_accel=-0.75, should_stop=False)
    sm = _make_sm(v_ego=v_ego, v_cruise=50.0, lead0=lead, model_v2=mv2)
    sm["controlsState"].curvature = 0.0
    sm["carState"].steeringAngleDeg = 0.0
    sm["carState"].leftBlinker = False
    sm["carState"].gasPressed = False
    sm["carState"].brakePressed = False
    planner.update(sm)
    assert planner.output_a_target_base <= -0.70

  # Fix B2: Step 1b must NOT over-brake at 19.2 kph, d=25.4m (1da--10) or 20.4 kph, d=30.1m (1d9--3)
  sh_1b_19 = StockComfortShaper(dt=0.05)
  sh_1b_19.reset(-0.35)
  r_1b_19 = sh_1b_19.shape(
    a_raw=-0.35, v_ego=19.2 / 3.6, lead_status=True, lead_radar=True,
    d_rel=25.4, v_rel=-19.2 / 3.6, v_lead=0.0, a_lead=0.0, stop_dist=3.5,
  )
  assert r_1b_19.lead_anticipated is False
  assert r_1b_19.a_target == pytest.approx(-0.35, abs=1e-6)

  sh_1b_20 = StockComfortShaper(dt=0.05)
  sh_1b_20.reset(-0.35)
  r_1b_20 = sh_1b_20.shape(
    a_raw=-0.35, v_ego=20.4 / 3.6, lead_status=True, lead_radar=True,
    d_rel=30.1, v_rel=-20.4 / 3.6, v_lead=0.0, a_lead=0.0, stop_dist=3.5,
  )
  assert r_1b_20.a_target >= -0.40

  # Fix C1: StockTrafficStopController detects red stop at 15 kph inside a 65 kph HDA zone
  class _SM(dict):
    def __init__(self, d):
      super().__init__(d)
      self.seen = {k: True for k in d}
      self.alive = {k: True for k in d}
      self.valid = {k: True for k in d}
      self.recv_time = {k: time.monotonic() for k in d}

  def _mv2_stop(v_x, x_end, action_a=-0.6):
    return NS(
      position=NS(x=np.linspace(0.0, x_end, 33), y=np.zeros(33), t=np.linspace(0.0, 10.0, 33)),
      velocity=NS(x=np.linspace(v_x, 0.0, 33)),
      action=NS(desiredAcceleration=action_a, shouldStop=(v_x < 1.0)),
    )

  ctrl = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  sm_hda = _SM({
    "modelV2": _mv2_stop(15.0 / 3.6, 18.0, -0.6),
    "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False)),
  })
  dec_hda = None
  for _ in range(10):
    dec_hda = ctrl.update(
      sm=sm_hda, v_ego=15.0 / 3.6, v_cruise=65.0 / 3.6, e2e_accel=-0.6,
      camera_bump_capped=True, traffic_light_detect_mode=1, signal_assist_mode=2,
    )
  assert ctrl.state == "stopping"
  assert dec_hda.traffic_state == TRAFFIC_STATE_RED

  # Still suppressed when actually near the camera cap (64 kph vs 65 kph)
  ctrl_cap = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  sm_cap = _SM({
    "modelV2": _mv2_stop(64.0 / 3.6, 40.0, -0.6),
    "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False)),
  })
  for _ in range(10):
    ctrl_cap.update(
      sm=sm_cap, v_ego=64.0 / 3.6, v_cruise=65.0 / 3.6, e2e_accel=-0.6,
      camera_bump_capped=True, traffic_light_detect_mode=1, signal_assist_mode=2,
    )
  assert ctrl_cap.state == "cruise"

  # Fix C2: 1da--9 shape — stopping at v=1.7 kph (0.47 m/s), d_stop=0.6m, uphill +3.7% holds <= -0.35
  ctrl_up = StockTrafficStopController(dt=0.05, enable_signal_runtime=False)
  ctrl_up.state = "stopping"
  ctrl_up.actual_stop_distance = 0.6
  dec_up = ctrl_up.update(
    sm=_SM({"modelV2": _mv2_stop(0.47, 0.6, -0.18), "radarState": NS(leadOne=NS(status=False), leadTwo=NS(status=False))}),
    v_ego=0.47, pitch=0.037, e2e_accel=-0.18, traffic_light_detect_mode=1, signal_assist_mode=2,
  )
  assert dec_up.a_cap is not None and dec_up.a_cap <= -0.35


def test_mid_range_steady_lead_envelope_and_no_lead_ghost_release():
  from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper
  from openpilot.selfdrive.controls.lib.stock_longitudinal_planner import StockLongitudinalPlanner
  from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import N, T_IDXS
  LongitudinalPlanSource = log.LongitudinalPlan.LongitudinalPlanSource

  # Fix 1a: 1dd seg 26 shape — steady cruising lead at 121 kph vs 87 kph, d=46m, a_lead=0.0
  sh_mid1 = StockComfortShaper(dt=0.05)
  sh_mid1.reset(-2.50)
  for _ in range(10):
    r_mid1 = sh_mid1.shape(
      a_raw=-3.84, v_ego=121.0 / 3.6, pitch=0.0, lead_status=True, lead_radar=True,
      d_rel=46.0, v_rel=(87.0 - 121.0) / 3.6, v_lead=87.0 / 3.6, a_lead=0.0,
      t_follow=1.05, stop_dist=6.0,
    )
  assert r_mid1.shaped is True
  assert -2.80 <= r_mid1.a_target <= -2.10

  # Fix 1b: 1e0 seg 35 shape — mid-range cut-in at 88 kph vs 69 kph, d=28.5m, a_lead=-0.13
  sh_mid2 = StockComfortShaper(dt=0.05)
  sh_mid2.reset(-2.00)
  for _ in range(10):
    r_mid2 = sh_mid2.shape(
      a_raw=-2.44, v_ego=88.4 / 3.6, pitch=0.0, lead_status=True, lead_radar=True,
      d_rel=28.5, v_rel=(69.0 - 88.4) / 3.6, v_lead=69.0 / 3.6, a_lead=-0.13,
      t_follow=1.05, stop_dist=6.0,
    )
  assert r_mid2.shaped is True
  assert r_mid2.a_target > -2.25

  # Fix 1 safety invariants: all MUST bypass immediately with zero shaping
  safety_cases = [
    # Hard-braking lead at 35m
    dict(a_raw=-3.60, v_ego=90.0 / 3.6, pitch=0.0, d_rel=35.0, v_rel=-5.0, v_lead=20.0, a_lead=-2.0),
    # Stopped/crawling lead at 35m
    dict(a_raw=-3.50, v_ego=70.0 / 3.6, pitch=0.0, d_rel=35.0, v_rel=-17.4, v_lead=2.0, a_lead=0.0),
    # Steep downhill
    dict(a_raw=-3.50, v_ego=90.0 / 3.6, pitch=-0.04, d_rel=40.0, v_rel=-6.0, v_lead=19.0, a_lead=0.0),
    # Close range (<24m)
    dict(a_raw=-3.50, v_ego=80.0 / 3.6, pitch=0.0, d_rel=18.0, v_rel=-5.0, v_lead=17.2, a_lead=0.0),
    # Low TTC (<2.2s)
    dict(a_raw=-3.50, v_ego=95.0 / 3.6, pitch=0.0, d_rel=25.0, v_rel=-12.0, v_lead=14.4, a_lead=0.0),
    # FCW active
    dict(a_raw=-3.50, v_ego=120.0 / 3.6, pitch=0.0, d_rel=46.0, v_rel=-9.0, v_lead=24.3, a_lead=0.0, fcw=True),
    # should_stop active
    dict(a_raw=-3.50, v_ego=120.0 / 3.6, pitch=0.0, d_rel=46.0, v_rel=-9.0, v_lead=24.3, a_lead=0.0, should_stop=True),
  ]
  for kwargs in safety_cases:
    sh_s = StockComfortShaper(dt=0.05)
    sh_s.reset(-1.0)
    r_s = sh_s.shape(lead_status=True, lead_radar=True, t_follow=1.05, stop_dist=6.0, **kwargs)
    assert r_s.a_target == pytest.approx(kwargs["a_raw"]), f"Safety bypass failed for {kwargs}"
    assert r_s.shaped is False, f"Unexpected shaping for {kwargs}"

  # Fix 2b: highway no-lead release ramps at 12.0 m/s^3 (urban stays 4.5 m/s^3, zero-cross <= 0.05)
  sh_hw = StockComfortShaper(dt=0.05)
  sh_hw.reset(-4.00)
  r_hw = sh_hw.shape(a_raw=-1.30, v_ego=92.0 / 3.6, lead_status=False)
  assert r_hw.a_target == pytest.approx(-4.00 + 12.0 * 0.05, abs=1e-4)

  sh_urb = StockComfortShaper(dt=0.05)
  sh_urb.reset(-1.80)
  r_urb = sh_urb.shape(a_raw=0.10, v_ego=8.0, lead_status=False)
  assert r_urb.a_target == pytest.approx(-1.80 + 4.50 * 0.05, abs=1e-4)

  sh_zc = StockComfortShaper(dt=0.05)
  sh_zc.reset(-0.20)
  r_zc = sh_zc.shape(a_raw=1.00, v_ego=90.0 / 3.6, lead_status=False)
  assert r_zc.a_target <= 0.05 + 1e-6

  # Fix 2a: planner ignores lingering phantom MPC braking (< -0.50) when neither leadOne nor leadTwo exists,
  # while retaining MPC when a lead exists or MPC >= -0.50
  class FakeGhostMpc:
    def __init__(self, v_ego, a_sol):
      self.source = LongitudinalPlanSource.lead0
      self.desired_distance = 0.0
      self.t_follow = 1.05
      self.stop_distance = 6.0
      self.crash_cnt = 0
      self.solve_time = 0.001
      self.v_solution = np.maximum(0.0, v_ego + a_sol * np.asarray(T_IDXS, dtype=float))
      self.a_solution = np.full(N + 1, a_sol)
      self.j_solution = np.zeros(N)
    def set_weights(self, *a, **kw): pass
    def set_cur_state(self, *a, **kw): pass
    def update(self, *a, **kw): pass

  cp = NS(openpilotLongitudinalControl=True, longitudinalActuatorDelay=0.2, vEgoStopping=0.3)
  params = NS(get_int=lambda _k: 0, get_bool=lambda _k: False)
  v_hw = 92.0 / 3.6

  def _run_planner(a_mpc, lead0=None, lead1=None, e2e_a=0.10):
    planner = StockLongitudinalPlanner(cp, init_v=v_hw, init_a=-3.2, mpc=FakeGhostMpc(v_hw, a_mpc), params=params)
    planner.a_cruise = 0.50  # Realistic highway cruise accel before lead suddenly exits
    sm = _make_sm(
      v_ego=v_hw, v_cruise=100.0,
      lead0=lead0 or NS(status=False),
      lead1=lead1 or NS(status=False),
      model_v2=_fake_model_v2(v_x=v_hw, action_accel=e2e_a, should_stop=False),
    )
    sm["controlsState"].curvature = 0.0
    sm["carState"].steeringAngleDeg = 0.0
    sm["carState"].leftBlinker = False
    sm["carState"].gasPressed = False
    sm["carState"].brakePressed = False
    planner.update(sm)
    return planner

  p_ghost = _run_planner(a_mpc=-3.20, e2e_a=0.05)
  assert p_ghost.mpc.source == LongitudinalPlanSource.e2e
  assert p_ghost.output_a_target_base >= 0.0

  p_lead = _run_planner(
    a_mpc=-3.20,
    lead0=NS(status=True, radar=True, dRel=25.0, vLead=20.0, vRel=-5.5, aLeadK=-3.0, aLeadTau=1.5, modelProb=0.9),
  )
  assert p_lead.mpc.source == LongitudinalPlanSource.lead0
  assert p_lead.output_a_target_base == pytest.approx(-3.20, abs=1e-4)

  p_mild = _run_planner(a_mpc=-0.30, e2e_a=0.20)
  assert p_mild.mpc.source == LongitudinalPlanSource.lead0
  assert p_mild.output_a_target_base == pytest.approx(-0.30, abs=1e-4)

