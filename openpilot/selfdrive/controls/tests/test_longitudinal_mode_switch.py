from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
import warnings

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from openpilot.cereal import car
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mode import (
  LONGITUDINAL_MODE_CARROT,
  LONGITUDINAL_MODE_PARAM,
  LONGITUDINAL_MODE_STOCK_10,
  can_switch_longitudinal_mode,
  longitudinal_mode_label,
)


def _hyundai_cp():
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


def test_can_switch_longitudinal_mode_safety_rules():
  # Offroad is always allowed
  ok, _ = can_switch_longitudinal_mode(started=False, engaged=False, gear="drive", v_ego=10.0)
  assert ok is True

  # Onroad + Park + standstill + disengaged -> allowed
  ok, _ = can_switch_longitudinal_mode(started=True, engaged=False, gear="park", v_ego=0.0)
  assert ok is True

  # Engaged -> blocked even in Park
  ok, msg = can_switch_longitudinal_mode(started=True, engaged=True, gear="park", v_ego=0.0)
  assert ok is False and "해제" in msg

  # Drive / Reverse / moving -> blocked
  for gear, speed in (("drive", 0.0), ("reverse", 0.0), ("neutral", 0.0), ("park", 0.3)):
    ok, msg = can_switch_longitudinal_mode(started=True, engaged=False, gear=gear, v_ego=speed)
    assert ok is False and "P(주차)" in msg

  assert longitudinal_mode_label(LONGITUDINAL_MODE_CARROT) == "CarrotPilot"
  assert longitudinal_mode_label(LONGITUDINAL_MODE_STOCK_10) == "OP 1.0 순정(하이브리드)"


def test_long_control_mode_separation_prevents_hyundai_vtarget_braking_spike():
  cp = _hyundai_cp()
  loc_carrot = LongControl(cp, stock_longitudinal_mode=False)
  loc_stock = LongControl(cp, stock_longitudinal_mode=True)

  assert loc_carrot.pid._k_p[1][0] == pytest.approx(1.0)
  assert loc_carrot.use_accel_pid is False
  assert loc_stock.pid._k_p == ([0.0, 4.0, 9.0], [0.20, 0.10, 0.0])
  assert loc_stock.use_accel_pid is True

  cs = NS(
    vEgo=20.0,
    aEgo=0.1,
    vCruise=100.0,
    brakePressed=False,
    gasPressed=False,
    carrotCruise=0,
    softHoldActive=0,
    cruiseState=NS(standstill=False),
  )
  # Even if vTargetNow were 0.0, stock 1.0 mode uses error = aTarget - aEgo + kf * aTarget
  long_plan = NS(
    aTarget=0.4,
    vTargetNow=0.0,
    jTargetNow=0.0,
    shouldStop=False,
    cruiseCoastingTarget=0.0,
    cruiseCoastingPercent=0,
    longitudinalPlanSource="cruise",
    fcw=False,
    cruiseTarget=100.0,
  )
  radar_state = NS(leadOne=NS(status=False, dRel=0.0))

  accel_stock, a_ff_stock, _ = loc_stock.update(True, cs, long_plan, [-3.5, 2.0], 0.0, radar_state)
  accel_carrot, _, _ = loc_carrot.update(True, cs, long_plan, [-3.5, 2.0], 0.0, radar_state)

  assert loc_stock.long_control_state == LongCtrlState.pid
  assert a_ff_stock == pytest.approx(0.4)
  assert accel_stock == pytest.approx(0.4)
  # Carrot mode uses vTargetNow - vEgo = -20 -> hits negative clip
  assert accel_carrot < -3.0


def test_web_api_blocks_mid_drive_mode_switch_and_soft_resets_when_parked(monkeypatch):
  from openpilot.selfdrive.carrot.server.features import params as params_feature

  async def _run():
    state = {"mode": 0, "cycle_requested": False}
    snapshot = {
      "services": {
        "deviceState": {"started": True},
        "selfdriveState": {"enabled": False},
        "controlsState": {"enabled": False},
        "carState": {"gearShifter": "drive", "vEgo": 12.0},
      }
    }

    class FakeParams:
      def put_bool(self, key, val):
        if key == "OnroadCycleRequested":
          state["cycle_requested"] = bool(val)

    monkeypatch.setattr(params_feature, "HAS_PARAMS", True)
    monkeypatch.setattr(params_feature, "Params", FakeParams)
    monkeypatch.setattr(params_feature, "get_settings_cached", lambda: ({}, {}, {LONGITUDINAL_MODE_PARAM: {"min": 0, "max": 1, "default": 0}}, []))
    monkeypatch.setattr(params_feature, "get_param_values", lambda names, defaults: {LONGITUDINAL_MODE_PARAM: state["mode"]})
    monkeypatch.setattr(params_feature, "set_param_value", lambda n, v, p=None: state.__setitem__("mode", int(v)))
    monkeypatch.setattr(params_feature, "append_param_change", lambda *a, **k: None)

    app = web.Application()
    with warnings.catch_warnings():
      if hasattr(web, "NotAppKeyWarning"):
        warnings.simplefilter("ignore", web.NotAppKeyWarning)
      app["realtime_broker"] = NS(last_snapshot=snapshot)
    app.router.add_post("/api/param_set", params_feature.api_param_set)

    async with TestClient(TestServer(app)) as client:
      # 1) Driving in D -> blocked with 409
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 409
      assert state["mode"] == 0
      assert state["cycle_requested"] is False

      # 2) Parked & disengaged onroad -> succeeds & triggers soft reset
      snapshot["services"]["carState"] = {"gearShifter": "park", "vEgo": 0.0}
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 200
      payload = await resp.json()
      assert payload["ok"] is True
      assert payload["soft_reset_triggered"] is True
      assert state["mode"] == 1
      assert state["cycle_requested"] is True

  asyncio.run(_run())


def test_ui_toggles_longitudinal_mode_confirm_and_soft_reset(monkeypatch):
  from openpilot.selfdrive.ui.layouts.settings import toggles as toggles_mod

  dialogs = []
  pushed = []

  class FakeDialogResult:
    CONFIRM = 1
    CANCEL = 0

  class FakeConfirmDialog:
    def __init__(self, text, confirm_text, rich=False, callback=None):
      self.text = text
      self.confirm_text = confirm_text
      self.rich = rich
      self.callback = callback
      dialogs.append(self)

  class FakeActionItem:
    def __init__(self, state=False):
      self.state = state
      self.enabled = True

    def set_state(self, state):
      self.state = bool(state)

    def set_enabled(self, enabled):
      self.enabled = bool(enabled)

  params_state = {"mode": 0, "cycle_requested": False}

  class FakeParams:
    def get_int(self, key):
      return params_state["mode"] if key == LONGITUDINAL_MODE_PARAM else 0

    def put_int(self, key, val):
      if key == LONGITUDINAL_MODE_PARAM:
        params_state["mode"] = int(val)

    def put_bool(self, key, val):
      if key == "OnroadCycleRequested":
        params_state["cycle_requested"] = bool(val)

  fake_ui = NS(
    started=True,
    engaged=False,
    sm=NS(valid={"carState": True}, __getitem__=lambda _self, k: NS(gearShifter="drive", vEgo=8.0)),
  )
  fake_ui.sm = {"carState": NS(gearShifter="drive", vEgo=8.0)}

  class FakeSM(dict):
    def __init__(self, d):
      super().__init__(d)
      self.valid = {"carState": True}

  fake_ui = NS(
    started=True,
    engaged=False,
    sm=FakeSM({"carState": NS(gearShifter="drive", vEgo=8.0)}),
  )

  monkeypatch.setattr(toggles_mod, "ui_state", fake_ui)
  monkeypatch.setattr(toggles_mod, "ConfirmDialog", FakeConfirmDialog)
  monkeypatch.setattr(toggles_mod, "DialogResult", FakeDialogResult)
  monkeypatch.setattr(toggles_mod, "gui_app", NS(push_widget=lambda w: pushed.append(w)))

  layout = object.__new__(toggles_mod.TogglesLayout)
  layout._params = FakeParams()
  layout._long_mode_toggle = NS(action_item=FakeActionItem(False))

  # 1) Moving in Drive -> revert toggle state & show warning dialog, no param change
  layout._handle_longitudinal_mode_toggle(True)
  assert layout._long_mode_toggle.action_item.state is False
  assert params_state["mode"] == 0
  assert len(pushed) == 1
  assert "P(주차)" in dialogs[-1].text

  # 2) Parked & disengaged onroad -> ConfirmDialog confirms & sets OnroadCycleRequested
  fake_ui.sm["carState"] = NS(gearShifter="park", vEgo=0.0)
  layout._handle_longitudinal_mode_toggle(True)
  assert len(pushed) == 2
  assert "소프트 리셋" in dialogs[-1].text
  dialogs[-1].callback(FakeDialogResult.CONFIRM)
  assert params_state["mode"] == 1
  assert params_state["cycle_requested"] is True


def test_web_api_refreshes_stale_broker_and_uses_is_onroad_fallback(monkeypatch):
  from openpilot.selfdrive.carrot.server.features import params as params_feature

  async def _run():
    state = {"mode": 0, "cycle_requested": False, "is_onroad": True, "polls": 0}
    stale_snapshot = {
      "services": {
        "deviceState": {"started": True},
        "selfdriveState": {"enabled": False},
        "controlsState": {"enabled": False},
        "carState": {"gearShifter": "drive", "vEgo": 12.0},
      }
    }

    class FakeBroker:
      def __init__(self):
        self.last_snapshot = stale_snapshot
        self.age = 5000

      def snapshot_age_ms(self):
        return self.age

      def poll(self, timeout=0):
        state["polls"] += 1
        self.age = 0
        self.last_snapshot = {
          "services": {
            "deviceState": {"started": True},
            "selfdriveState": {"enabled": False},
            "controlsState": {"enabled": False},
            "carState": {"gearShifter": "park", "vEgo": 0.0},
          }
        }
        return self.last_snapshot

    class FakeParams:
      def get_bool(self, key):
        return state["is_onroad"] if key == "IsOnroad" else False

      def put_bool(self, key, val):
        if key == "OnroadCycleRequested":
          state["cycle_requested"] = bool(val)

    monkeypatch.setattr(params_feature, "HAS_PARAMS", True)
    monkeypatch.setattr(params_feature, "Params", FakeParams)
    monkeypatch.setattr(params_feature, "get_settings_cached", lambda: ({}, {}, {LONGITUDINAL_MODE_PARAM: {"min": 0, "max": 1, "default": 0}}, []))
    monkeypatch.setattr(params_feature, "get_param_values", lambda names, defaults: {LONGITUDINAL_MODE_PARAM: state["mode"]})
    monkeypatch.setattr(params_feature, "set_param_value", lambda n, v, p=None: state.__setitem__("mode", int(v)))
    monkeypatch.setattr(params_feature, "append_param_change", lambda *a, **k: None)

    broker = FakeBroker()
    app = web.Application()
    with warnings.catch_warnings():
      if hasattr(web, "NotAppKeyWarning"):
        warnings.simplefilter("ignore", web.NotAppKeyWarning)
      app["realtime_broker"] = broker
      app["realtime_broker_poll_lock"] = asyncio.Lock()
    app.router.add_post("/api/param_set", params_feature.api_param_set)

    async with TestClient(TestServer(app)) as client:
      # 1) Stale drive snapshot refreshes to parked snapshot -> succeeds & soft-resets
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 200
      payload = await resp.json()
      assert state["polls"] == 1
      assert payload["soft_reset_triggered"] is True
      assert state["mode"] == 1
      assert state["cycle_requested"] is True

      # 2) Empty/unpolled broker while IsOnroad=True -> treated as started=True -> 409 blocked (unknown gear)
      broker.last_snapshot = {}
      broker.age = 0  # skip poll so snapshot stays empty
      state["cycle_requested"] = False
      resp2 = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 0})
      assert resp2.status == 409
      assert state["mode"] == 1
      assert state["cycle_requested"] is False

  asyncio.run(_run())


def test_web_api_probes_cereal_when_broker_excludes_carstate(monkeypatch):
  from openpilot.selfdrive.carrot.server.features import params as params_feature

  async def _run():
    state = {
      "mode": 0,
      "cycle_requested": False,
      "is_onroad": True,
      "probe_calls": 0,
      "probe_result": (False, False, "drive", 5.0),
    }

    production_snapshot = {
      "services": {
        "selfdriveState": {"enabled": False},
        "navRoute": {"count": 0},
      }
    }

    class FakeParams:
      def get_bool(self, key):
        return state["is_onroad"] if key == "IsOnroad" else False

      def put_bool(self, key, val):
        if key == "OnroadCycleRequested":
          state["cycle_requested"] = bool(val)

    def fake_probe(timeout_s=0.35):
      state["probe_calls"] += 1
      return state["probe_result"]

    monkeypatch.setattr(params_feature, "HAS_PARAMS", True)
    monkeypatch.setattr(params_feature, "Params", FakeParams)
    monkeypatch.setattr(params_feature, "_probe_live_cereal_switch_context", fake_probe)
    monkeypatch.setattr(params_feature, "get_settings_cached", lambda: ({}, {}, {LONGITUDINAL_MODE_PARAM: {"min": 0, "max": 1, "default": 0}}, []))
    monkeypatch.setattr(params_feature, "get_param_values", lambda names, defaults: {LONGITUDINAL_MODE_PARAM: state["mode"]})
    monkeypatch.setattr(params_feature, "set_param_value", lambda n, v, p=None: state.__setitem__("mode", int(v)))
    monkeypatch.setattr(params_feature, "append_param_change", lambda *a, **k: None)

    app = web.Application()
    with warnings.catch_warnings():
      if hasattr(web, "NotAppKeyWarning"):
        warnings.simplefilter("ignore", web.NotAppKeyWarning)
      app["realtime_broker"] = NS(last_snapshot=production_snapshot, snapshot_age_ms=lambda: 0)
    app.router.add_post("/api/param_set", params_feature.api_param_set)

    async with TestClient(TestServer(app)) as client:
      # 1) Onroad + driving in D -> 409 blocked
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 409
      assert state["probe_calls"] == 1
      assert state["mode"] == 0
      assert state["cycle_requested"] is False

      # 2) Onroad + engaged in Park -> 409 blocked with disengage message
      state["probe_result"] = (False, True, "park", 0.0)
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 409
      body = await resp.json()
      assert "해제" in body["error"]
      assert state["probe_calls"] == 2
      assert state["mode"] == 0

      # 3) Onroad + parked & disengaged -> 200 OK & triggers soft reset
      state["probe_result"] = (False, False, "park", 0.0)
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 1})
      assert resp.status == 200
      body = await resp.json()
      assert body["ok"] is True
      assert body["soft_reset_triggered"] is True
      assert state["probe_calls"] == 3
      assert state["mode"] == 1
      assert state["cycle_requested"] is True

      # 4) Offroad (IsOnroad=False) -> 200 OK immediately without probing cereal
      state["is_onroad"] = False
      state["cycle_requested"] = False
      state["probe_result"] = (False, False, "drive", 10.0)
      resp = await client.post("/api/param_set", json={"name": LONGITUDINAL_MODE_PARAM, "value": 0})
      assert resp.status == 200
      body = await resp.json()
      assert body["ok"] is True
      assert body["soft_reset_triggered"] is False
      assert state["probe_calls"] == 3
      assert state["mode"] == 0

  asyncio.run(_run())


def test_probe_live_cereal_switch_context_handles_frame_zero_and_no_controls_enabled(monkeypatch):
  import openpilot.cereal.messaging as messaging
  from openpilot.selfdrive.carrot.server.features import params as params_feature

  requested = []

  class FakeSubMaster:
    def __init__(self, services):
      requested.append(list(services))
      assert "controlsState" not in services
      self.frame = -1
      self.seen = {s: False for s in services}
      self.updated = {s: False for s in services}
      self.recv_frame = {s: -1 for s in services}
      self._data = {
        "carState": NS(gearShifter="park", vEgo=0.0),
        "selfdriveState": NS(enabled=False),
        "deviceState": NS(started=False),
      }

    def update(self, timeout=50):
      self.frame += 1
      # First frame has recv_frame == 0 (valid message on frame 0!)
      for s in ("carState", "selfdriveState"):
        self.seen[s] = True
        self.updated[s] = True
        self.recv_frame[s] = self.frame

    def __getitem__(self, s):
      return self._data[s]

  monkeypatch.setattr(messaging, "SubMaster", FakeSubMaster)
  result = params_feature._probe_live_cereal_switch_context()
  assert requested == [["carState", "selfdriveState", "deviceState"]]
  assert result == (False, False, "park", 0.0)
