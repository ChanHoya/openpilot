from functools import partial
from types import SimpleNamespace

from openpilot.cereal import car, log
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState, long_control_state_trans


# Supply the current controller inputs for these no-lead state transitions.
transition = partial(long_control_state_trans, a_ego=0.0, stopping_accel=-0.5, radarState=log.RadarState.new_message())
class TestLongControlStateTransition:

  def test_stay_stopped(self):
    CP = car.CarParams.new_message()
    active = True
    current_state = LongCtrlState.stopping
    next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=True, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=True, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=False, cruise_standstill=True)
    assert next_state == LongCtrlState.stopping
    next_state = transition(CP, active, current_state, v_ego=1.0,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.pid
    active = False
    next_state = transition(CP, active, current_state, v_ego=1.0,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.off

def test_engage():
  CP = car.CarParams.new_message()
  active = True
  current_state = LongCtrlState.off
  next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=True, brake_pressed=False, cruise_standstill=False)
  assert next_state == LongCtrlState.stopping
  next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=True, cruise_standstill=False)
  assert next_state == LongCtrlState.stopping
  next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=False, cruise_standstill=True)
  assert next_state == LongCtrlState.stopping
  next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
  assert next_state == LongCtrlState.pid

def test_starting():
  CP = car.CarParams.new_message(startingState=True, vEgoStarting=0.5)
  active = True
  current_state = LongCtrlState.starting
  next_state = transition(CP, active, current_state, v_ego=0.1,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
  assert next_state == LongCtrlState.starting
  next_state = transition(CP, active, current_state, v_ego=1.0,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
  assert next_state == LongCtrlState.pid


def test_mode0_high_speed_accel_pid_overshoot_capped():
  def _make_cp():
    cp = car.CarParams.new_message(brand="hyundai", openpilotLongitudinalControl=True)
    cp.longitudinalTuning.kpBP = [0.0]
    cp.longitudinalTuning.kpV = [1.0]
    cp.longitudinalTuning.kiBP = [0.0]
    cp.longitudinalTuning.kiV = [0.0]
    cp.longitudinalTuning.kf = 1.0
    cp.stopAccel = -2.0
    cp.stoppingDecelRate = 0.8
    cp.vEgoStarting = 0.5
    return cp

  def _make_cs(v_kph, a_ego=0.2):
    return SimpleNamespace(
      vEgo=v_kph / 3.6,
      aEgo=a_ego,
      brakePressed=False,
      gasPressed=False,
      carrotCruise=0,
      softHoldActive=0,
      cruiseState=SimpleNamespace(standstill=False),
      vCruise=100.0,
    )

  def _make_plan(a_target, v_target_kph):
    return SimpleNamespace(
      aTarget=a_target,
      vTargetNow=v_target_kph / 3.6,
      jTargetNow=0.2,
      shouldStop=False,
      longitudinalPlanSource='cruise',
      fcw=False,
      cruiseTarget=100.0,
      cruiseCoastingTarget=0.0,
      cruiseCoastingPercent=0,
    )

  radar = SimpleNamespace(leadOne=SimpleNamespace(status=False), leadTwo=SimpleNamespace(status=False))

  # 1) Mode 0 at 60 km/h with vTargetNow 1.0 m/s ahead of vEgo: PID overshoot capped at +0.15
  lc_m0 = LongControl(_make_cp(), stock_longitudinal_mode=False)
  out_high, a_ff, _ = lc_m0.update(True, _make_cs(60.0), _make_plan(0.85, 63.6), [-3.5, 2.0], 0.0, radar)
  assert abs(out_high - (a_ff + 0.15)) < 1e-6

  # 2) Mode 0 at low speed (20 km/h): uncapped PID overshoot (> +0.15)
  lc_low = LongControl(_make_cp(), stock_longitudinal_mode=False)
  out_low, a_ff_low, _ = lc_low.update(True, _make_cs(20.0), _make_plan(0.85, 23.6), [-3.5, 2.0], 0.0, radar)
  assert out_low > a_ff_low + 0.30

  # 3) Mode 0 braking (aTarget < 0): untouched
  lc_brk = LongControl(_make_cp(), stock_longitudinal_mode=False)
  out_brk, a_ff_brk, _ = lc_brk.update(True, _make_cs(60.0, -0.5), _make_plan(-0.80, 56.4), [-3.5, 2.0], 0.0, radar)
  assert out_brk < a_ff_brk - 0.50

  # 4) Mode 1 (stock_longitudinal_mode=True) uses accel PID and stays untouched
  lc_m1 = LongControl(_make_cp(), stock_longitudinal_mode=True)
  out_m1, a_ff_m1, _ = lc_m1.update(True, _make_cs(60.0), _make_plan(0.85, 63.6), [-3.5, 2.0], 0.0, radar)
  assert abs(out_m1 - a_ff_m1) < 1e-6
