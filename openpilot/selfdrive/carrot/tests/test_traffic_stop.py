import pytest

from openpilot.selfdrive.carrot.traffic_stop import (
  MODEL_LEAD_STOP_OFFSET_M,
  TrafficStopModelLeadMatcher,
  get_traffic_stop_distance_adjust,
  get_traffic_stop_obstacle_distance,
  is_traffic_stop_entry_allowed,
)


def test_signal_obstacle_is_unmodified_outside_cruise_safe_distance():
  assert get_traffic_stop_obstacle_distance(130.0, 120.0, 0.0) == pytest.approx(130.0)


def test_signal_obstacle_matches_historical_behavior_at_release_distance():
  assert get_traffic_stop_obstacle_distance(50.0, 120.0, 0.0) == pytest.approx(50.0)
  assert get_traffic_stop_obstacle_distance(40.0, 120.0, 0.0) == pytest.approx(40.0)


def test_signal_obstacle_releases_smoothly_between_cruise_and_50m():
  cruise_obstacle = 120.0
  distances = [120.0, 110.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0]
  obstacles = [get_traffic_stop_obstacle_distance(distance, cruise_obstacle, 0.0) for distance in distances]

  assert obstacles[0] == pytest.approx(cruise_obstacle)
  assert obstacles[-1] == pytest.approx(50.0)
  assert obstacles == sorted(obstacles, reverse=True)
  for signal_distance, obstacle_distance in zip(distances, obstacles, strict=True):
    assert signal_distance <= obstacle_distance <= cruise_obstacle


def test_signal_obstacle_begins_with_a_small_constraint_and_strengthens_gradually():
  cruise_obstacle = 120.0
  assert get_traffic_stop_obstacle_distance(110.0, cruise_obstacle, 0.0) == pytest.approx(118.5714286)
  assert get_traffic_stop_obstacle_distance(85.0, cruise_obstacle, 0.0) == pytest.approx(102.5)
  assert get_traffic_stop_obstacle_distance(60.0, cruise_obstacle, 0.0) == pytest.approx(68.5714286)


def test_configured_distance_adjust_is_applied_before_release():
  assert get_traffic_stop_obstacle_distance(100.0, 120.0, -2.0) == pytest.approx(113.0857143)
  assert get_traffic_stop_obstacle_distance(1.0, 120.0, -2.0) == 0.0


def model_lead_match_update(matcher, *, stop_distance=50.0, lead_distance=52.0,
                            lead_probability=0.97, lead_velocity=0.1,
                            lead_x_std=2.0, lead_y_std=0.3, lead_v_std=0.2,
                            stop_active=True, allow_confirmation=True,
                            active_lead=False):
  return matcher.update(
    stop_active=stop_active,
    allow_confirmation=allow_confirmation,
    active_lead=active_lead,
    stop_distance=stop_distance,
    lead_probability=lead_probability,
    lead_distance=lead_distance,
    lead_velocity=lead_velocity,
    lead_x_std=lead_x_std,
    lead_y_std=lead_y_std,
    lead_v_std=lead_v_std,
  )


def test_stationary_model_lead_confirms_two_meter_stop_offset_after_five_frames():
  matcher = TrafficStopModelLeadMatcher()

  for _ in range(4):
    assert model_lead_match_update(matcher) == 0.0
  assert model_lead_match_update(matcher) == MODEL_LEAD_STOP_OFFSET_M


def test_stationary_model_lead_offset_latches_until_stop_or_real_lead_takes_over():
  matcher = TrafficStopModelLeadMatcher()
  for _ in range(5):
    model_lead_match_update(matcher)

  assert model_lead_match_update(matcher, lead_probability=0.0) == MODEL_LEAD_STOP_OFFSET_M
  assert model_lead_match_update(matcher, active_lead=True) == 0.0

  for _ in range(5):
    model_lead_match_update(matcher)
  assert model_lead_match_update(matcher, stop_active=False) == 0.0


@pytest.mark.parametrize("invalid_input", [
  {"lead_probability": 0.89},
  {"lead_velocity": 2.1},
  {"lead_distance": 54.0},
  {"lead_x_std": 5.1},
  {"lead_y_std": 0.76},
  {"lead_v_std": 1.51},
  {"lead_x_std": -0.1},
  {"allow_confirmation": False},
])
def test_stationary_model_lead_rejects_uncertain_or_unrelated_candidates(invalid_input):
  matcher = TrafficStopModelLeadMatcher()
  for _ in range(10):
    assert model_lead_match_update(matcher, **invalid_input) == 0.0


def test_model_lead_offset_replaces_signal_adjust_only_for_confirmed_vehicle_stop():
  assert get_traffic_stop_distance_adjust(-1.7, 10.0, 0.0) == pytest.approx(-1.7)
  assert get_traffic_stop_distance_adjust(-1.7, 0.05, 0.0) == pytest.approx(-2.0)
  assert get_traffic_stop_distance_adjust(-1.7, 10.0, MODEL_LEAD_STOP_OFFSET_M) == pytest.approx(2.0)
  assert get_traffic_stop_distance_adjust(-1.7, 0.05, MODEL_LEAD_STOP_OFFSET_M) == pytest.approx(2.0)


def test_elantra_log_geometry_uses_the_two_meter_gap_as_the_virtual_vehicle_position():
  # Near the supplied stop, the planner's remaining stop distance was 5.3 m
  # while the stationary model lead was about 7.2 m away. The ordinary stopped
  # signal adjustment placed the obstacle behind the ego target; +2 m restores
  # the approximate vehicle position and lets the 5.5 m fixed gap do its job.
  stop_distance = 5.3
  cruise_obstacle = 120.0
  ordinary_adjust = get_traffic_stop_distance_adjust(-1.7, 0.05, 0.0)
  vehicle_adjust = get_traffic_stop_distance_adjust(-1.7, 0.05, MODEL_LEAD_STOP_OFFSET_M)

  ordinary_obstacle = get_traffic_stop_obstacle_distance(stop_distance, cruise_obstacle, ordinary_adjust)
  vehicle_obstacle = get_traffic_stop_obstacle_distance(stop_distance, cruise_obstacle, vehicle_adjust)

  assert ordinary_obstacle == pytest.approx(3.3)
  assert vehicle_obstacle == pytest.approx(7.3)
  assert vehicle_obstacle - 5.5 == pytest.approx(1.8)


@pytest.mark.parametrize("steering_angle_deg", [-49.9, -20.0, 0.0, 20.0, 49.9])
def test_traffic_stop_entry_is_allowed_below_50_degrees(steering_angle_deg):
  assert is_traffic_stop_entry_allowed(steering_angle_deg)


@pytest.mark.parametrize("steering_angle_deg", [-50.0, 50.0, -90.0, 90.0])
def test_traffic_stop_entry_is_blocked_at_or_above_50_degrees(steering_angle_deg):
  assert not is_traffic_stop_entry_allowed(steering_angle_deg)


def test_check_model_stopping_scarab_red_light_and_non_signal_guards():
  from types import SimpleNamespace
  from openpilot.selfdrive.carrot.carrot_functions import CarrotPlanner, TrafficState, XState

  def _make_planner(mode=1):
    p = CarrotPlanner.__new__(CarrotPlanner)
    p.vFilter = SimpleNamespace(process=lambda x: x)
    p.xState = XState.e2eCruise
    p.trafficLightDetectMode = mode
    p.stopSignCount = 0
    p.startSignCount = 0
    p.trafficState = TrafficState.off
    return p

  # 19f--11 +714.3s style: v=59.3 kph (16.47 m/s), mx=97.6m, y=-9.5m, mvE=18kph (5.0 m/s), mvA=-0.45
  p = _make_planner()
  p.check_model_stopping(
    60.0, [16.47, 5.0], 16.47, -0.08, 97.6, [0.0, -9.5], 1000.0,
    model_desired_accel=-0.45, steering_angle_deg=-5.1, desired_source="",
  )
  assert p.trafficState == TrafficState.red

  # 19f--11 +715.1s style: driver taps brake (aE=-1.38 < -1.0) while Scarab strongly requests stop (mvA=-1.10, mvE=8.8kph)
  p2 = _make_planner()
  p2.check_model_stopping(
    60.0, [15.72, 2.44], 15.72, -1.38, 67.1, [0.0, -4.0], 1000.0,
    model_desired_accel=-1.10, steering_angle_deg=-5.3, desired_source="",
  )
  assert p2.trafficState == TrafficState.red

  # Non-signal guard: curve steering or vturn/cam source with Scarab mild decel must NOT trigger false red
  p_curve = _make_planner()
  p_curve.check_model_stopping(
    60.0, [16.47, 12.5], 16.47, -0.2, 97.6, [0.0, -9.5], 1000.0,
    model_desired_accel=-0.45, steering_angle_deg=25.0, desired_source="",
  )
  assert p_curve.trafficState == TrafficState.off

  p_vturn = _make_planner()
  p_vturn.check_model_stopping(
    60.0, [16.47, 12.5], 16.47, -0.2, 97.6, [0.0, -9.5], 1000.0,
    model_desired_accel=-0.45, steering_angle_deg=2.0, desired_source="vturn",
  )
  assert p_vturn.trafficState == TrafficState.off

  p_cam = _make_planner()
  p_cam.check_model_stopping(
    60.0, [16.47, 12.5], 16.47, -0.2, 97.6, [0.0, -9.5], 1000.0,
    model_desired_accel=-0.45, steering_angle_deg=2.0, desired_source="cam", desired_speed_kph=50.0,
  )
  assert p_cam.trafficState == TrafficState.off

  # HDA/camera road where ego is ALREADY below the camera speed limit must still allow Scarab red-light detection
  p_hda_below = _make_planner()
  p_hda_below.check_model_stopping(
    90.0, [16.1, 3.4], 16.1, -1.13, 81.6, [0.0, 6.4], 1000.0,
    model_desired_accel=-0.78, steering_angle_deg=-5.6, desired_source="hda", desired_speed_kph=65.0,
  )
  assert p_hda_below.trafficState == TrafficState.red
