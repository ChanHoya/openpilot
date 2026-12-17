from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import VCruiseCarrot, _PARAM_SLOTS_COUNT


class _CountingParams:
  def __init__(self, initial=None):
    self.store = dict(initial or {})
    self.calls = []

  def _read(self, key, default):
    self.calls.append(key)
    return self.store.get(key, default)

  def get_int(self, key):
    return int(self._read(key, 0))

  def get_float(self, key):
    return float(self._read(key, 0.0))

  def get_bool(self, key):
    return bool(self._read(key, False))


def _make_helper(initial=None):
  helper = VCruiseCarrot.__new__(VCruiseCarrot)
  helper.frame = 0
  helper.nRoadLimitSpeed = 50.0
  helper.params = _CountingParams(initial)
  return helper


def test_staggered_param_polling_initial_load_and_bounded_per_frame():
  helper = _make_helper({
    "AutoCruiseControl": 1,
    "SoftHoldOnCancel": True,
    "UseLaneLineSpeed": 60,
    "AutoRoadSpeedLimitOffset": 10,
    "AutoNaviSpeedSafetyFactor": 105,
    "CruiseSpeed1": 0.0,
    "CruiseSpeed2": 80.0,
    "CruiseSpeed3": 100.0,
    "CruiseSpeed4": 110.0,
    "CruiseSpeed5": 120.0,
  })

  helper.update_params(True)
  assert len(helper.params.calls) == _PARAM_SLOTS_COUNT
  assert helper.useLaneLineSpeed == 60
  assert helper.useLaneLineSpeedApply == 60
  assert helper._cruise_speed_table == [60.0, 80.0, 100.0, 110.0, 120.0]

  helper.params.calls.clear()
  helper.params.store["CruiseSpeed2"] = 90.0
  helper.params.store["UseLaneLineSpeed"] = 70

  for frame in range(1, _PARAM_SLOTS_COUNT * 4 + 1):
    helper.frame = frame
    before = len(helper.params.calls)
    helper.update_params(True)
    delta = len(helper.params.calls) - before
    assert delta == (1 if frame % 4 == 0 else 0)

  assert len(helper.params.calls) == _PARAM_SLOTS_COUNT
  assert len(set(helper.params.calls)) == _PARAM_SLOTS_COUNT
  assert helper.useLaneLineSpeed == 70
  assert helper.useLaneLineSpeedApply == 70
  assert helper._cruise_speed_table[1] == 90.0


def test_road_limit_speed_updates_table_without_full_param_reads():
  helper = _make_helper({
    "AutoRoadSpeedLimitOffset": -1,
    "AutoNaviSpeedSafetyFactor": 110,
    "CruiseSpeed1": 0.0,
  })
  helper.nRoadLimitSpeed = 60.0
  helper.update_params(True)
  assert helper._cruise_speed_table[0] == 66.0

  helper.params.calls.clear()
  helper.frame = 10  # not % 4 == 0, only rebuilds table in memory
  helper.nRoadLimitSpeed = 80.0
  helper.update_params(True)
  assert len(helper.params.calls) == 0
  assert abs(helper._cruise_speed_table[0] - 88.0) < 1e-6


def test_metric_toggle_triggers_immediate_full_reload():
  helper = _make_helper({"AutoCruiseControl": 100, "CruiseSpeed2": 50.0})
  helper.update_params(True)
  assert helper.autoCruiseControl == 100.0
  assert helper._cruise_speed_table[1] == 50.0

  helper.params.calls.clear()
  helper.frame = 3  # not % 4 == 0
  helper.update_params(False)
  assert len(helper.params.calls) == _PARAM_SLOTS_COUNT
  assert abs(helper.autoCruiseControl - 100.0 * CV.MPH_TO_KPH) < 1e-6
  assert abs(helper._cruise_speed_table[1] - 50.0 * CV.MPH_TO_KPH) < 1e-6
