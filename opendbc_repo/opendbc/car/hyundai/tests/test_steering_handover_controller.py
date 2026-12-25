from types import SimpleNamespace as NS

import pytest

from opendbc.car import Bus, structs
from opendbc.car.hyundai import carcontroller, hyundaicanfd
from opendbc.car.hyundai.values import CAR, HyundaiFlags


def setup_controller(monkeypatch, *, mode=None, angle=True, camera=True):
  settings = {"MaxAngleFrames": 89}
  if mode is not None:
    settings["SteerHandoverMode"] = mode  # leftover value on an upgraded device

  def get_int(key):
    assert key != "SteerHandoverMode", "retired setting must not be read"
    return settings.get(key, 0)

  params = NS(get_int=get_int, get_bool=lambda key: False)
  monkeypatch.setattr(carcontroller, "Params", lambda: params)
  monkeypatch.setattr(hyundaicanfd, "Params", lambda: params)
  # Keep actual angle limiting, legacy authority and steering
  # CAN packing. Unrelated cluster/button paths are outside this fixture.
  monkeypatch.setattr(hyundaicanfd, "create_lfahda_cluster", lambda *a, **kw: [])
  monkeypatch.setattr(hyundaicanfd, "create_lfa_icon_non_camera_scc", lambda *a, **kw: [])
  monkeypatch.setattr(carcontroller.CarController, "create_button_messages", lambda *a, **kw: [])
  flags = HyundaiFlags.CANFD
  if angle:
    flags |= HyundaiFlags.ANGLE_CONTROL
  if camera:
    flags |= HyundaiFlags.CAMERA_SCC
  cp = structs.CarParams(carFingerprint=CAR.KIA_EV6, flags=int(flags), wheelbase=3.0, steerRatio=14.26)
  controller = carcontroller.CarController({Bus.pt: "hyundai_canfd_generated"}, cp)
  controller.lkas_max_torque = 25
  cs = NS(out=structs.CarState(canValid=True, steeringPressed=True, steeringTorque=300, vEgoRaw=15),
          modelV2=NS(frameId=1, position=NS(yStd=[0.1] * 33)), is_metric=True,
          adrv_0x161=None, mdps=None, steer_touch_2af=None, lfa_alt={}, lfa={})
  cc = structs.CarControl(enabled=True, latActive=True)
  cc.actuators.steeringAngleDeg = 0.5
  return controller, cs, cc, settings


def step(controller, cs, cc, *, fresh=True):
  if fresh:
    cs.modelV2.frameId = controller.frame // 5 + 1
  return controller.update(cc.as_reader(), cs, (controller.frame + 1) * 10_000_000)


@pytest.mark.parametrize("camera", [False, True])
def test_experimental_output_reaches_can_without_mutating_legacy(monkeypatch, camera):
  controller, cs, cc, _ = setup_controller(monkeypatch, mode=3, camera=camera)
  for _ in range(115):
    actuators, messages = step(controller, cs, cc)
  assert 70 < actuators.torqueOutputCan <= 80
  assert controller.lkas_max_torque == 25
  assert cs.out.steeringPressed
  if camera:
    data = next(data for address, data, bus in messages if address == 0xCB)
    assert abs(data[6] - actuators.torqueOutputCan) <= 0.5
  else:
    data = next(data for address, data, bus in messages if address == 0x12A)
    assert abs(data[12] - actuators.torqueOutputCan) <= 0.5
  assert actuators.steeringAngleDeg == pytest.approx(0.5)


@pytest.mark.parametrize("saved", [None, 0, 1, 2, 3, -1, 99])
def test_combined_recovery_is_standard_regardless_of_retired_setting(monkeypatch, saved):
  controller, cs, cc, _ = setup_controller(monkeypatch, mode=saved)
  for _ in range(115):
    output, _ = step(controller, cs, cc)
  assert controller.steer_handover.mode == 3
  assert 70 < output.torqueOutputCan <= 80
  assert controller.lkas_max_torque == 25


def test_retired_setting_changes_cannot_reset_recovery(monkeypatch):
  controller, cs, cc, settings = setup_controller(monkeypatch)
  for _ in range(100):
    step(controller, cs, cc)
  assert controller.steer_handover.state == "offering"
  offer_since = controller.steer_handover.offer_since
  for saved in (0, 1, 2, 3):
    settings["SteerHandoverMode"] = saved
    for _ in range(5):
      output, _ = step(controller, cs, cc)
    assert controller.steer_handover.mode == 3
    assert controller.steer_handover.offer_since == offer_since
    assert controller.steer_handover.effort is not None
  # The unchanged no-response timeout may start gradual withdrawal here.
  assert output.torqueOutputCan > 25


@pytest.mark.parametrize("bad_input", ["can", "temporary", "permanent", "model", "uncertain", "frozen"])
def test_controller_rejects_unhealthy_or_stale_input(monkeypatch, bad_input):
  controller, cs, cc, _ = setup_controller(monkeypatch, mode=3)
  for _ in range(115):
    step(controller, cs, cc)
  if bad_input == "can":
    cs.out.canValid = False
  elif bad_input == "temporary":
    cs.out.steerFaultTemporary = True
  elif bad_input == "permanent":
    cs.out.steerFaultPermanent = True
  elif bad_input == "model":
    cs.modelV2 = None
  elif bad_input == "uncertain":
    cs.modelV2.position.yStd = [0.5] * 33
  for _ in range(20):
    actuators, _ = step(controller, cs, cc, fresh=bad_input not in ("frozen", "model"))
  assert actuators.torqueOutputCan == 25


@pytest.mark.parametrize("camera", [False, True])
def test_torque_control_does_not_call_handover(monkeypatch, camera):
  def unexpected_handover(*args, **kwargs):
    pytest.fail("torque-control platform must not use angle handover")

  traces = []
  for mode in range(4):
    controller, cs, cc, _ = setup_controller(monkeypatch, mode=mode, angle=False, camera=camera)
    monkeypatch.setattr(controller.steer_handover, "update", unexpected_handover)
    cc.actuators.torque = 0.1
    trace = [step(controller, cs, cc) for _ in range(120)]
    traces.append([(a.torqueOutputCan, a.steeringAngleDeg, messages) for a, messages in trace])
    assert controller.steer_handover.mode == 0
  assert all(trace == traces[0] for trace in traces[1:])


def test_disengagement_clears_authority_and_experimental_evidence(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch, mode=3)
  for _ in range(115):
    step(controller, cs, cc)
  cc.latActive = False
  output, messages = step(controller, cs, cc)
  assert output.torqueOutputCan == 0
  assert next(data[6] for address, data, bus in messages if address == 0xCB) == 0
  assert controller.steer_handover.effort is None


@pytest.mark.parametrize("camera", [False, True])
def test_combined_recovery_preserves_legacy_angle_commands(monkeypatch, camera):
  angles = []
  for legacy in (False, True):
    controller, cs, cc, _ = setup_controller(monkeypatch, camera=camera)
    if legacy:
      monkeypatch.setattr(controller.steer_handover, "update", lambda **kw: kw["baseline"])
    trace = []
    for tick in range(300):
      cc.actuators.steeringAngleDeg = 30 if tick < 150 else -10
      cs.out.steeringAngleDeg = 25 if tick < 120 else 20
      cs.out.steeringTorque = 350 if tick < 100 else 0
      cs.out.steeringPressed = tick < 100
      output, _ = step(controller, cs, cc)
      trace.append(output.steeringAngleDeg)
    angles.append(trace)
  assert all(trace == angles[0] for trace in angles[1:])


@pytest.mark.parametrize("camera", [False, True])
def test_recovery_selected_total_cap_reaches_both_can_paths(monkeypatch, camera):
  controller, cs, cc, _ = setup_controller(monkeypatch, camera=camera)
  cc.actuators.steeringAngleDeg = 12
  for _ in range(100):
    step(controller, cs, cc)
  cs.out.steeringPressed = False
  cs.out.steeringTorque = 0
  for _ in range(10):
    step(controller, cs, cc)
  assert controller.steer_handover.state == "recover"
  # Force the independent legacy recovery ahead: it cannot bypass the helper.
  controller.lkas_max_torque = 250
  output, messages = step(controller, cs, cc)
  assert 25 < output.torqueOutputCan < 80
  address, byte = (0xCB, 6) if camera else (0x12A, 12)
  data = next(data for addr, data, _ in messages if addr == address)
  assert abs(data[byte] - output.torqueOutputCan) <= 0.5


@pytest.mark.parametrize('angle', [False, True])
def test_missing_camera_template_cannot_accumulate_first_transmitted_command(monkeypatch, angle):
  controller, cs, cc, settings = setup_controller(monkeypatch, angle=angle)
  settings.update(CustomSteerMax=409, CustomSteerDeltaUp=3)
  cs.out.steeringPressed = False
  cs.out.steeringTorque = 0
  cs.out.steeringAngleDeg = -2.2
  cc.actuators.torque = 1.0
  cc.actuators.steeringAngleDeg = 30
  attr = 'lfa_alt' if angle else 'lfa'
  setattr(cs, attr, None)
  address = 0xCB if angle else 0x12A
  for _ in range(200):
    output, messages = step(controller, cs, cc)
    assert not any(addr == address for addr, _, _ in messages)
    assert output.torqueOutputCan == 0
    assert controller.apply_torque_last == 0
    assert controller.apply_angle_last == pytest.approx(-2.2)
    assert controller.lkas_max_torque == 0
    assert cc.latActive  # local guard must not mutate the subscription
  setattr(cs, attr, {})
  output, messages = step(controller, cs, cc)
  data = next(data for addr, data, _ in messages if addr == address)
  if angle:
    assert output.torqueOutputCan == controller.params.ANGLE_MIN_TORQUE
    assert abs(output.steeringAngleDeg - cs.out.steeringAngleDeg) <= 1.0
    assert data[6] == controller.params.ANGLE_MIN_TORQUE
  else:
    assert output.torqueOutputCan == 3
    assert ((int.from_bytes(data, 'little') >> 41) & 0x7ff) - 1024 == 3


@pytest.mark.parametrize('angle', [False, True])
def test_initial_template_guard_does_not_rearm_during_operation(monkeypatch, angle):
  controller, cs, cc, _ = setup_controller(monkeypatch, angle=angle)
  cs.out.steeringPressed = False
  cs.out.steeringTorque = 0
  cc.actuators.torque = 1.0
  cc.actuators.steeringAngleDeg = 30
  step(controller, cs, cc)
  assert controller.steering_template_ready
  setattr(cs, 'lfa_alt' if angle else 'lfa', None)
  for _ in range(10):
    output, _ = step(controller, cs, cc)
    assert output.torqueOutputCan > 0
  cc.latActive = False
  step(controller, cs, cc)
  cc.latActive = True
  output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan > 0 and controller.steering_template_ready


def _press_then_recover(controller, cs, cc, press_frames):
  cs.out.steeringPressed, cs.out.steeringTorque = True, 300
  for _ in range(press_frames):
    step(controller, cs, cc)
  cs.out.steeringPressed, cs.out.steeringTorque = False, 0
  for _ in range(200):
    step(controller, cs, cc)
  assert controller.lkas_max_torque >= controller.angle_max_torque


def test_short_press_blips_do_not_stretch_recovery(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  _press_then_recover(controller, cs, cc, 100)
  assert controller.repeated_override_count == 0 and controller.full_recovery_frames > 0
  for _ in range(3):
    _press_then_recover(controller, cs, cc, 20)  # 0.2 s hand-resting blip
  assert controller.repeated_override_count == 0
  _press_then_recover(controller, cs, cc, 40)  # 0.4 s real press inside the 5 s window
  assert controller.repeated_override_count == 1


def test_resting_hands_keep_full_lane_keeping_authority(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.steeringPressed = False
  cs.out.steeringTorque = 80  # 0.32 ratio: keep full authority for lane-keeping
  for _ in range(30):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan == pytest.approx(250.0)

  # Moderate hands-on-wheel tracking (0.58 ratio) without steeringPressed retains full authority
  cs.out.steeringTorque = 145
  for _ in range(30):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan == pytest.approx(250.0)

  # Even with blinker active, light/moderate non-pressed hand torque keeps full authority
  cs.out.leftBlinker = True
  cs.out.steeringTorque = 130  # 0.52 ratio
  for _ in range(30):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan == pytest.approx(250.0)


def test_active_turn_override_yields_deeply_and_holds_against_snapback(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.rightBlinker = True
  cc.actuators.steeringAngleDeg = 0.0
  cs.out.steeringAngleDeg = -30.0
  cs.out.steeringPressed = True
  cs.out.steeringTorque = -300
  for _ in range(25):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan <= 5.0

  # Strong turn effort (>= 1.6x threshold) yields down to 0
  cs.out.steeringTorque = -450
  for _ in range(10):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan == pytest.approx(0.0)

  # Releasing pressed while driver still holds high torque (0.70 >= 0.60) unblocks deep cap
  # cleanly to rejoin SteeringHandover (~25-35) without snapping back toward full authority
  cs.out.steeringPressed = False
  cs.out.steeringTorque = -175
  for _ in range(50):
    output, _ = step(controller, cs, cc)
  assert 25.0 <= output.torqueOutputCan <= 35.0

  # Once driver torque drops below 0.60 with steeringPressed False (resting hand at 0.50),
  # recovery is not stalled at <= 5 or <= 25 and climbs above 100 within ~80 ticks (0.8s)
  cs.out.rightBlinker = False
  cs.out.steeringTorque = -125
  for _ in range(80):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan > 100.0

  # Once driver completely releases wheel, authority recovers cleanly toward full cap
  cs.out.steeringTorque = 0
  for _ in range(250):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan == pytest.approx(250.0)


def test_corner_reaction_torque_without_press_preserves_holding_authority(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.steeringPressed = False
  cs.out.leftBlinker = False
  cs.out.rightBlinker = False
  for i in range(60):
    # Realistic 18f_13 corner reaction torque oscillation below/near STEER_THRESHOLD (250) without steeringPressed
    cs.out.steeringTorque = -180 - (i % 10) * 9  # -180..-261
    output, _ = step(controller, cs, cc)
    assert output.torqueOutputCan >= 140.0


def test_non_pressed_moderate_torque_breaks_override_latch_deadlock(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.steeringPressed = True
  cs.out.steeringTorque = 300
  for _ in range(25):
    step(controller, cs, cc)
  assert controller.lkas_max_torque <= controller.params.ANGLE_MIN_TORQUE + 1.0

  # Release press while column torque lingers at 0.70 ratio (175 / 250, like 190_26)
  cs.out.steeringPressed = False
  cs.out.steeringTorque = 175
  for _ in range(50):
    output, _ = step(controller, cs, cc)
  # Anti-snapback hold preserved for the first 0.5 s
  assert output.torqueOutputCan <= 40.0

  # After bounded 1.0 s unlatch + recovery, authority climbs past deadlock (>120)
  for _ in range(200):
    output, _ = step(controller, cs, cc)
  assert output.torqueOutputCan > 120.0


def test_brief_non_blinker_reaction_spike_does_not_slam_deep_yield_to_zero(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.leftBlinker = False
  cs.out.rightBlinker = False
  cc.actuators.steeringAngleDeg = 20.0
  cs.out.steeringAngleDeg = 15.0  # 5 deg angle error (>3.0)
  cs.out.steeringPressed = True
  cs.out.steeringTorque = -320  # 1.28x threshold (<1.55)
  for _ in range(5):  # 0.05 s brief spike (<0.10 s)
    step(controller, cs, cc)
  assert controller.override_deep_yield_cap >= controller.params.ANGLE_MIN_TORQUE


def test_apply_steer_angle_limits_physics_low_speed_and_reengage_damping():
  # Standstill / crawl (0..1.5 m/s) stays tight (<= 0.35..0.55 deg/tick) instead of 0.8..1.1
  step_0 = carcontroller.apply_steer_angle_limits_physics(
    desired_sw_deg=45.0, last_sw_deg=0.0, v_ego=0.0, steering_sw_deg=0.0,
    lat_active=True, wheelbase_m=3.0, steer_ratio=14.0, steer_sw_max_deg=450.0,
  )
  assert 0.0 < step_0 <= 0.35 + 1e-6

  step_15 = carcontroller.apply_steer_angle_limits_physics(
    desired_sw_deg=45.0, last_sw_deg=0.0, v_ego=1.5, steering_sw_deg=0.0,
    lat_active=True, wheelbase_m=3.0, steer_ratio=14.0, steer_sw_max_deg=450.0,
  )
  assert 0.0 < step_15 <= 0.55 + 1e-6

  # Seg 36 t=2207 shape: v_ego=1.9 m/s (6.9 kph) re-engage with large error (>15 deg) stays <= 0.55 deg/tick
  step_reengage = carcontroller.apply_steer_angle_limits_physics(
    desired_sw_deg=-31.0, last_sw_deg=13.0, v_ego=1.9, steering_sw_deg=13.0,
    lat_active=True, wheelbase_m=3.0, steer_ratio=14.0, steer_sw_max_deg=450.0,
  )
  assert abs(step_reengage - 13.0) <= 0.55 + 1e-6

  # Unwinding from large angle (>= MAX_ANGLE=85 deg) retains quicker return safety path
  step_unwind = carcontroller.apply_steer_angle_limits_physics(
    desired_sw_deg=0.0, last_sw_deg=100.0, v_ego=2.0, steering_sw_deg=100.0,
    lat_active=True, wheelbase_m=3.0, steer_ratio=14.0, steer_sw_max_deg=450.0,
  )
  assert abs(step_unwind - 100.0) >= 1.4


def test_blinker_brief_mild_torque_brush_does_not_slam_deep_yield(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch)
  controller.lkas_max_torque = 250
  cs.out.rightBlinker = True
  cs.out.steeringPressed = True
  cs.out.steeringTorque = -260  # 1.04x threshold: brief mild reaction brush
  for _ in range(3):
    step(controller, cs, cc)
  assert controller.override_deep_yield_cap > 200.0


def test_canfd_non_camera_scc_applies_catchup_jerk_l(monkeypatch):
  controller, cs, cc, _ = setup_controller(monkeypatch, camera=False)
  controller.hyundai_jerk.params.get_float = lambda _k: 0.0
  monkeypatch.setattr(hyundaicanfd, "create_ccnc_messages", lambda *a, **kw: [])
  monkeypatch.setattr(hyundaicanfd, "create_fca_warning_light", lambda *a, **kw: [])
  monkeypatch.setattr(hyundaicanfd, "create_acc_control", lambda *a, **kw: (None, -1.5))
  controller.CP.openpilotLongitudinalControl = True
  cc.longActive = True
  cc.actuators.longControlState = carcontroller.LongCtrlState.pid
  cc.actuators.accel = -1.5
  cc.actuators.aTarget = -1.5
  cc.actuators.jerk = -0.2
  cs.out.aEgo = 0.0
  cs.out.brakePressed = False
  cs.out.gasPressed = False
  cs.out.cruiseState.available = True
  cs.paddle_button_prev = 0
  cs.paddle_hold_frames = 0
  cs.scc_control = {"ACC_ObjRelSpd": 0.0, "InfoDisplay": 0}
  cs.softHoldActive = 0
  controller._canfd_scc_active_last = True
  controller.accel_value_last = 0.0
  controller.frame = 2
  step(controller, cs, cc)
  assert controller.hyundai_jerk.jerk_l >= 4.4


