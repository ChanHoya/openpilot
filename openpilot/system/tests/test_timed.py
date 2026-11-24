from types import SimpleNamespace
import time

from openpilot.system import timed


def test_set_time_uses_sudo_and_respects_threshold(monkeypatch):
  calls = []
  monkeypatch.setattr(timed.time, "time", lambda: 1700000000.0)
  monkeypatch.setattr(timed.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))

  # Within CLOCK_SYNC_DIFF_SEC -> no subprocess call
  assert timed.set_time(1700000001.5) is False
  assert calls == []

  # Outside threshold -> sudo date -s @epoch + best-effort hwclock -w
  assert timed.set_time(1700000045.4) is True
  assert calls[0][0] == ["sudo", "date", "-s", "@1700000045"]
  assert calls[0][1].get("check") is True
  assert calls[1][0] == ["sudo", "hwclock", "-w"]


def test_pick_valid_gps_falls_back_to_alt_service_and_filters_stale():
  now_mono = 500.0
  valid_epoch_ms = int((1795000000.0) * 1000)

  class FakeSM:
    def __init__(self, updated, monos, data):
      self.updated = updated
      self.logMonoTime = monos
      self._data = data

    def __getitem__(self, k):
      return self._data[k]

  sm_ok = FakeSM(
    {"gpsLocation": False, "gpsLocationExternal": True},
    {"gpsLocation": int(499.0 * 1e9), "gpsLocationExternal": int(499.5 * 1e9)},
    {
      "gpsLocation": SimpleNamespace(hasFix=False, unixTimestampMillis=0),
      "gpsLocationExternal": SimpleNamespace(hasFix=True, unixTimestampMillis=valid_epoch_ms, longitude=127.1),
    },
  )
  gps, epoch = timed.pick_valid_gps(sm_ok, ("gpsLocation", "gpsLocationExternal"), now_mono=now_mono)
  assert gps is not None
  assert abs(epoch - 1795000000.0) < 1e-3

  # Stale external GPS (> 2.0s old) is ignored
  sm_stale = FakeSM(
    {"gpsLocation": False, "gpsLocationExternal": True},
    {"gpsLocation": int(499.0 * 1e9), "gpsLocationExternal": int(497.0 * 1e9)},
    {
      "gpsLocation": SimpleNamespace(hasFix=False, unixTimestampMillis=0),
      "gpsLocationExternal": SimpleNamespace(hasFix=True, unixTimestampMillis=valid_epoch_ms, longitude=127.1),
    },
  )
  gps_none, _ = timed.pick_valid_gps(sm_stale, ("gpsLocation", "gpsLocationExternal"), now_mono=now_mono)
  assert gps_none is None
