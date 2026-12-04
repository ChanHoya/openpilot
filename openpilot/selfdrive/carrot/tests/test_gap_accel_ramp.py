from types import SimpleNamespace

from openpilot.selfdrive.carrot.carrot_serv import CarrotServ
from openpilot.selfdrive.carrot.deceleration_source import deceleration_source_presentation


class _FakeSM:
  def __init__(self, long_active=True):
    self.alive = {"carControl": True}
    self._cc = SimpleNamespace(longActive=long_active)

  def __getitem__(self, key):
    assert key == "carControl"
    return self._cc


def _make_serv():
  serv = CarrotServ.__new__(CarrotServ)
  serv.gap_ramp_speed = 0.0
  serv.gap_ramp_last_time = None
  return serv


def _make_cs(v_cruise=120.0, gas=False, brake=False):
  return SimpleNamespace(vCruise=v_cruise, gasPressed=gas, brakePressed=brake)


def test_gap_accel_ramp_activates_on_large_gap_and_ramps_smoothly():
  serv = _make_serv()
  sm = _FakeSM(long_active=True)
  cs = _make_cs(v_cruise=120.0)

  # Screenshot case: v_ego=66, v_cruise=120, road sentinel desiredSpeed=200
  spd, src = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=66.0, now=10.0)
  assert src == "acc"
  assert spd == 76

  # Advance 1.5 s behind truck (v_ego still 66): ramps +4.0/s -> ~82, capped to v_ego + 13 = 79
  spd2, src2 = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=66.0, now=10.5)
  spd3, src3 = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=66.0, now=11.0)
  spd4, src4 = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=66.0, now=11.5)
  assert src2 == src3 == src4 == "acc"
  assert 76 <= spd2 <= spd3 <= spd4 <= 79

  # Now lane clears and car accelerates cleanly up to 114: exits to MAX ("road", 200)
  spd5, src5 = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=114.0, now=12.0)
  assert (spd5, src5) == (200, "road")


def test_brake_release_road_limit_auto_set_ramps_gradually_city_and_highway():
  sm = _FakeSM(long_active=True)

  # City scenario: braked to 30 km/h -> Option B auto-sets v_cruise to 60 km/h
  serv_city = _make_serv()
  spd, src = serv_city._apply_gap_accel_ramp(sm, _make_cs(v_cruise=60.0), 200, "road", v_ego_kph=30.0, now=1.0)
  assert (spd, src) == (40, "acc")

  # Highway scenario: braked to 30 km/h -> Option B auto-sets v_cruise to 100 km/h
  serv_hwy = _make_serv()
  spd, src = serv_hwy._apply_gap_accel_ramp(sm, _make_cs(v_cruise=100.0), 200, "road", v_ego_kph=30.0, now=1.0)
  assert (spd, src) == (40, "acc")
  serv_hwy._apply_gap_accel_ramp(sm, _make_cs(v_cruise=100.0), 200, "road", v_ego_kph=31.5, now=1.5)
  spd2, src2 = serv_hwy._apply_gap_accel_ramp(sm, _make_cs(v_cruise=100.0), 200, "road", v_ego_kph=33.0, now=2.0)
  assert src2 == "acc" and 43 <= spd2 <= 46


def test_gap_accel_ramp_yields_to_lower_cam_or_vturn():
  serv = _make_serv()
  sm = _FakeSM(long_active=True)
  cs = _make_cs(v_cruise=120.0)

  # cam 72 < v_ego(66)+10(76) -> cam 72 wins and ramp doesn't activate (gap 72-66=6 <= 12)
  spd, src = serv._apply_gap_accel_ramp(sm, cs, 72, "cam", v_ego_kph=66.0, now=10.0)
  assert (spd, src) == (72, "cam")

  # Even if already active (v_ego=50, cam=72 -> 72-50=22 > 12, ramp starts at 60), later cam drops to 58 -> cam wins!
  spd, src = serv._apply_gap_accel_ramp(sm, cs, 72, "cam", v_ego_kph=50.0, now=11.0)
  assert (spd, src) == (60, "acc")
  spd, src = serv._apply_gap_accel_ramp(sm, cs, 58, "cam", v_ego_kph=50.0, now=11.2)
  assert (spd, src) == (58, "cam")


def test_gap_accel_ramp_preserves_standstill_takeoff_and_resets_on_gas_or_disengage():
  serv = _make_serv()
  sm = _FakeSM(long_active=True)
  cs = _make_cs(v_cruise=120.0)

  # Below 10 kph standstill launch must stay untouched; >= 10 kph activates smooth acc ramp
  for v in (0.0, 5.0, 9.5):
    spd, src = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=v, now=1.0)
    assert (spd, src) == (200, "road")

  spd_12, src_12 = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=12.0, now=1.5)
  assert (spd_12, src_12) == (22, "acc")

  # Reset before checking 60 kph activation
  serv.gap_ramp_speed = 0.0
  serv.gap_ramp_last_time = None

  # Activate at 60 kph
  spd, src = serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=60.0, now=2.0)
  assert (spd, src) == (70, "acc")

  # Gas override resets immediately
  spd, src = serv._apply_gap_accel_ramp(sm, _make_cs(v_cruise=120.0, gas=True), 200, "road", v_ego_kph=62.0, now=2.1)
  assert (spd, src) == (200, "road")
  assert serv.gap_ramp_speed == 0.0

  # Disengage resets immediately
  serv._apply_gap_accel_ramp(sm, cs, 200, "road", v_ego_kph=60.0, now=3.0)
  spd, src = serv._apply_gap_accel_ramp(_FakeSM(long_active=False), cs, 200, "road", v_ego_kph=60.0, now=3.1)
  assert (spd, src) == (200, "road")
  assert serv.gap_ramp_speed == 0.0


def test_acc_source_presentation_is_green():
  assert deceleration_source_presentation("acc") == ("acc", 1)
