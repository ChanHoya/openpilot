import time
from types import SimpleNamespace
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper


def make_car_state(left_blinker=False):
  return SimpleNamespace(
    canValid=True,
    leftBlinker=left_blinker,
    rightBlinker=False,
    vEgo=20.0,
    aEgo=0.0,
    trailerConnected=False,
    steeringTorque=0.0,
    steeringPressed=False,
  )


class TestDesireHelperDriverIntent:
  def setup_method(self):
    self.helper = DesireHelper()
    self.helper._update_params_periodic = lambda: None
    self.helper._process_sides = lambda car, model, radar: None
    self.helper._check_desire_state = lambda model, car, maneuver: None
    self.helper.laneChangeNeedTorque = 0
    self.helper.laneChangeBsd = 0
    self.helper.laneLineCheck = 0

    side = self.helper.left
    side.lane_available = True
    side.edge_available = False
    side.dist_to_edge_far = 2.0
    side.lane_change_available_geom = True
    side.lane_change_available = True
    side.side_object_detected = False
    side.bsd_hold_counter = 0
    side.lane_line_info_mod = 0
    side.lane_line_info_edge_detect = False
    side.lane_change_available_released = False
    side.lane_available_trigger = False
    side.lane_appeared = False
    side.lane_exist_count.counter = 10

    self.carrot_man = SimpleNamespace(
      atcType="fork left",
      carrotCmdIndex=0,
      carrotCmd="",
      carrotArg="",
    )

  def update(self, left_blinker=False, lateral_active=True):
    self.helper.update(
      make_car_state(left_blinker),
      SimpleNamespace(),
      lateral_active,
      0.1,
      self.carrot_man,
      SimpleNamespace(),
    )

  def test_driver_blinker_rearms_lane_change_while_atc_desire_is_already_active(self):
    # The first ATC frame is intentionally ignored when its type changes.
    self.update()

    # ATC keeps the combined desire high while lateral control leaves the FSM off.
    self.update(lateral_active=False)
    assert self.helper.prev_desire_enabled
    assert self.helper.lane_change_state == log.LaneChangeState.off

    # A new physical blinker request must be treated as fresh driver intent even
    # though the combined ATC/driver desire has no rising edge.
    self.update(left_blinker=True)
    assert self.helper.lane_change_state == log.LaneChangeState.preLaneChange

    self.update(left_blinker=True)
    assert self.helper.lane_change_state == log.LaneChangeState.laneChangeStarting

  def test_atc_desire_alone_does_not_rearm_lane_change(self):
    self.update()
    self.update(lateral_active=False)

    self.update()

    assert self.helper.lane_change_state == log.LaneChangeState.off

  @pytest.mark.parametrize('block', ['inactive', 'can', 'speed', 'trailer'])
  def test_bluetooth_lane_request_rejected_by_existing_gates(self, block):
    state = make_car_state()
    state.canValid = block != 'can'
    state.vEgo = 0 if block == 'speed' else 20
    state.trailerConnected = block == 'trailer'
    self.carrot_man.atcType = ''
    seen = []
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: seen.append(allowed))
    self.helper.update(state, SimpleNamespace(), block != 'inactive', .1, self.carrot_man, SimpleNamespace())
    assert seen == [False]
    assert self.helper.lane_change_state == log.LaneChangeState.off

  def test_bluetooth_lane_request_does_not_skip_blindspot(self):
    self.carrot_man.atcType = ''
    self.helper.laneChangeBsd = 1
    self.helper.left.bsd_hold_counter = 10
    self.helper.left.lane_change_available = False
    self.helper.bluetooth_commands = SimpleNamespace(read=lambda allowed: 'laneLeft' if allowed else None)
    self.update()
    self.update()
    assert self.helper.lane_change_state != log.LaneChangeState.laneChangeStarting


class TestAtcNoPreLaneMove:
  def setup_method(self):
    self.helper = DesireHelper()
    self.helper._update_params_periodic = lambda: None
    self.helper._process_sides = lambda car, model, radar: None
    self.helper._check_desire_state = lambda model, car, maneuver: None
    self.helper.laneChangeNeedTorque = 0
    self.helper.laneChangeBsd = 0
    self.helper.laneLineCheck = 0
    self.helper.laneChangeDelay = 0.0
    for side in (self.helper.left, self.helper.right):
      side.lane_available = True
      side.edge_available = False
      side.dist_to_edge_far = 2.0
      side.lane_change_available_geom = True
      side.lane_change_available = True
      side.side_object_detected = False
      side.bsd_hold_counter = 0
      side.lane_line_info_raw = 15
      side.lane_line_info_mod = 5
      side.lane_line_info_edge_detect = False
      side.lane_change_available_released = False
      side.lane_available_trigger = False
      side.lane_appeared = False
      side.lane_exist_count.counter = 10

  def run(self, atc_type, dist, *, highway=True, frames=10):
    car = make_car_state()
    car.vehicleNaviControlledAccessRoad = highway
    car.gearShifter = "drive"
    car.steerFaultTemporary = car.steerFaultPermanent = False
    car.leftBlindspot = car.rightBlindspot = car.tbtRightRearBlocked = False
    car.tbtRearInputsAvailable = True
    radar = SimpleNamespace(radarErrors=SimpleNamespace(canError=False, radarFault=False,
                            wrongConfig=False, radarUnavailableTemporary=False),
                            leadsLeft=[], leadsRight=[], leadLeft=SimpleNamespace(status=False),
                            leadRight=SimpleNamespace(status=False))
    carrot_man = SimpleNamespace(atcType=atc_type, xDistToTurn=dist, carrotCmdIndex=0, carrotCmd="", carrotArg="")
    for _ in range(frames):
      car.laneLineInfoMonoTime = int((time.monotonic() - 0.01) * 1e9)
      self.helper.update(car, SimpleNamespace(), True, 0.1, carrot_man, radar, atc_valid=True)
    return self.helper.lane_change_state, self.helper.lane_change_direction

  @pytest.mark.parametrize('atc_type,dist,highway', [
    ('fork right prepare', 1500, True),
    ('fork left prepare', 1500, True),
    ('turn right prepare', 400, False),
    ('turn left prepare', 400, False),
  ])
  def test_prepare_guidance_does_not_start_automatic_lane_change(self, atc_type, dist, highway):
    assert self.run(atc_type, dist, highway=highway)[0] == log.LaneChangeState.off

  def test_left_fork_remains_manual_only(self):
    assert self.run('fork left', 150, highway=True)[0] != log.LaneChangeState.laneChangeStarting


def test_default_lane_line_check_blocks_solid_and_yellow_lines_with_torque_override():
  helper = DesireHelper()
  assert helper.laneLineCheck == 2

  def _side_eval(left_raw, right_raw):
    cs = SimpleNamespace(
      leftLaneLine=left_raw,
      rightLaneLine=right_raw,
      leftBlindspot=False,
      rightBlindspot=False,
      vEgo=20.0,
    )
    from openpilot.selfdrive.modeld.constants import ModelConstants
    n_pts = len(ModelConstants.T_IDXS)
    x_pts = [float(i) * 3.0 for i in range(n_pts)]
    empty_line = SimpleNamespace(x=x_pts, y=[1.8] * n_pts)
    left_outer = SimpleNamespace(x=x_pts, y=[-5.4] * n_pts)
    left_cur = SimpleNamespace(x=x_pts, y=[-1.8] * n_pts)
    right_outer = SimpleNamespace(x=x_pts, y=[5.4] * n_pts)
    edges = [SimpleNamespace(x=x_pts, y=[-8.0] * n_pts),
             SimpleNamespace(x=x_pts, y=[8.0] * n_pts)]
    md = SimpleNamespace(
      laneLines=[left_outer, left_cur, empty_line, right_outer],
      laneLineProbs=[1.0, 1.0, 1.0, 1.0],
      roadEdges=edges,
    )
    rs = SimpleNamespace(
      leadLeft=SimpleNamespace(status=False),
      leadRight=SimpleNamespace(status=False),
      leadsLeft=[],
      leadsRight=[],
    )
    helper._process_sides(cs, md, rs)
    return helper.left.lane_change_available_geom, helper.right.lane_change_available_geom

  # White solid (11) / yellow solid (21) / yellow dashed (20) blocked; white dashed (10) allowed
  for _ in range(10):
    l_solid, r_dashed = _side_eval(11, 10)
  assert (l_solid, r_dashed) == (False, True)

  for _ in range(5):
    l_yel_dash, r_yel_solid = _side_eval(20, 21)
  assert (l_yel_dash, r_yel_solid) == (False, False)

  # ONNX solid (1) blocked; ONNX dashed (0) allowed
  for _ in range(5):
    l_onnx_solid, r_onnx_dash = _side_eval(1, 0)
  assert (l_onnx_solid, r_onnx_dash) == (False, True)

  # Under default mode 2, automatic blinker without torque stays blocked on solid line, while driver torque overrides
  helper._update_params_periodic = lambda: None
  helper._process_sides = lambda car, model, radar: None
  helper._check_desire_state = lambda model, car, maneuver: None
  helper.laneChangeNeedTorque = 0
  helper.laneChangeBsd = 0
  side = helper.right
  side.lane_available = True
  side.edge_available = False
  side.dist_to_edge_far = 2.0
  side.lane_line_info_raw = 11
  side.lane_line_info_mod = 1
  side.lane_change_available_geom = False
  side.lane_change_available = False
  side.side_object_detected = False
  side.bsd_hold_counter = 0
  side.lane_line_info_edge_detect = False
  side.lane_change_available_released = False
  side.lane_available_trigger = False
  side.lane_appeared = False
  side.lane_exist_count.counter = 10
  cs_no_tq = SimpleNamespace(
    canValid=True, leftBlinker=False, rightBlinker=True, vEgo=20.0, aEgo=0.0,
    trailerConnected=False, steeringTorque=0.0, steeringPressed=False,
  )
  cm = SimpleNamespace(atcType="", carrotCmdIndex=0, carrotCmd="", carrotArg="")
  helper.update(cs_no_tq, SimpleNamespace(), True, 0.1, cm, SimpleNamespace())
  helper.update(cs_no_tq, SimpleNamespace(), True, 0.1, cm, SimpleNamespace())
  assert helper.lane_change_state == log.LaneChangeState.preLaneChange

  cs_tq = SimpleNamespace(
    canValid=True, leftBlinker=False, rightBlinker=True, vEgo=20.0, aEgo=0.0,
    trailerConnected=False, steeringTorque=-1.0, steeringPressed=True,
  )
  helper.update(cs_tq, SimpleNamespace(), True, 0.1, cm, SimpleNamespace())
  assert helper.lane_change_state == log.LaneChangeState.laneChangeStarting


@pytest.mark.parametrize("raw_line,side_obj", [(21, False), (20, False), (11, True)])
def test_lane_line_check_2_blocks_yellow_lines_and_side_object_even_with_torque(raw_line, side_obj):
  helper = DesireHelper()
  helper._update_params_periodic = lambda: None
  helper._process_sides = lambda car, model, radar: None
  helper._check_desire_state = lambda model, car, maneuver: None
  helper.laneLineCheck = 2
  helper.laneChangeNeedTorque = 0
  helper.laneChangeBsd = 0

  side = helper.right
  side.lane_available = True
  side.edge_available = False
  side.dist_to_edge_far = 2.0
  side.lane_line_info_raw = raw_line
  side.lane_line_info_mod = raw_line % 10
  side.lane_change_available_geom = False
  side.lane_change_available = False
  side.side_object_detected = side_obj
  side.bsd_hold_counter = 0
  side.lane_line_info_edge_detect = False
  side.lane_change_available_released = False
  side.lane_available_trigger = False
  side.lane_appeared = False
  side.lane_exist_count.counter = 10

  cs_tq = SimpleNamespace(
    canValid=True, leftBlinker=False, rightBlinker=True, vEgo=20.0, aEgo=0.0,
    trailerConnected=False, steeringTorque=-1.0, steeringPressed=True,
  )
  cm = SimpleNamespace(atcType="", carrotCmdIndex=0, carrotCmd="", carrotArg="")
  helper.update(cs_tq, SimpleNamespace(), True, 0.1, cm, SimpleNamespace())
  helper.update(cs_tq, SimpleNamespace(), True, 0.1, cm, SimpleNamespace())
  assert helper.lane_change_state != log.LaneChangeState.laneChangeStarting
