#!/usr/bin/env python3
import datetime
import subprocess
import threading
import time
from typing import NoReturn

import openpilot.cereal.messaging as messaging
from openpilot.common.time_helpers import min_date, MAX_DATE, system_time_valid
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.gps import get_gps_location_service
from openpilot.system.timezone_helper import (
  SOURCE_PRIORITY, current_source, apply_timezone,
  timezone_from_internet, timezone_from_gps,
)

CLOCK_SYNC_DIFF_SEC = 3.0


def set_time(new_epoch: float) -> bool:
  # new_epoch: GPS에서 받은 UNIX epoch(UTC 초). 화면 시계(localtime)는 시스템시계 + 타임존을
  # 읽으므로, 시스템시계를 GPS UTC로만 정확히 맞추면 로컬 시각으로 표시된다.
  diff = abs(time.time() - new_epoch)
  if diff < CLOCK_SYNC_DIFF_SEC:
    cloudlog.debug(f"Time diff too small: {diff:.1f}s")
    return False

  cloudlog.info(f"Setting system time from GPS (diff {diff:.1f}s)")
  try:
    # '@<epoch>'는 절대 UTC 순간을 지정 -> 타임존 이중변환 버그 없음.
    # sudo 필수: 일반 권한의 `date -s`는 조용히 실패한다.
    subprocess.run(["sudo", "date", "-s", f"@{int(round(new_epoch))}"], check=True)
    # RTC에도 기록해 다음 부팅(지하주차장 등 GPS 무수신 구간) 초기 시각 오차를 줄인다.
    try:
      subprocess.run(["sudo", "hwclock", "-w"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
      pass
    return True
  except subprocess.CalledProcessError:
    cloudlog.exception("timed.failed_setting_time")
    return False


def publish_clocks(pm: messaging.PubMaster) -> None:
  msg = messaging.new_message('clocks')
  msg.valid = system_time_valid()
  msg.clocks.wallTimeNanos = time.time_ns()
  pm.send('clocks', msg)


def pick_valid_gps(sm: messaging.SubMaster, services: tuple[str, ...], now_mono: float | None = None):
  mono = time.monotonic() if now_mono is None else now_mono
  for svc in services:
    if not sm.updated.get(svc, False):
      continue
    if (mono - sm.logMonoTime[svc] / 1e9) > 2.0:
      continue
    gps = sm[svc]
    if not getattr(gps, "hasFix", False):
      continue
    gps_epoch = float(gps.unixTimestampMillis) / 1000.0
    try:
      gps_time = datetime.datetime.fromtimestamp(gps_epoch)
    except (OSError, OverflowError, ValueError):
      continue
    if gps_time < min_date() or gps_time > MAX_DATE:
      continue
    return gps, gps_epoch
  return None, 0.0


def _start_wifi_tz_lookup(params: Params, lock: threading.Lock, state: dict[str, bool]) -> None:
  with lock:
    if state["running"]:
      return
    state["running"] = True

  def _worker() -> None:
    try:
      tz = timezone_from_internet()
      if tz is not None:
        apply_timezone(tz, "wifi", params)
    except Exception:
      pass
    finally:
      with lock:
        state["running"] = False

  threading.Thread(target=_worker, daemon=True).start()


def main() -> NoReturn:
  """
    timed has two responsibilities:
    - getting the current time from GPS
    - publishing the time in the logs

    AGNOS will also use NTP to update the time.
  """

  params = Params()
  preferred_gps = get_gps_location_service(params)
  alt_gps = 'gpsLocation' if preferred_gps == 'gpsLocationExternal' else 'gpsLocationExternal'
  gps_services = (preferred_gps, alt_gps)

  pm = messaging.PubMaster(['clocks'])
  sm = messaging.SubMaster(list(gps_services))

  last_tz_attempt = 0.0
  last_time_sync = 0.0
  tz_lock = threading.Lock()
  tz_state = {"running": False}

  while True:
    sm.update(500)
    publish_clocks(pm)

    now_mono = time.monotonic()
    gps, gps_epoch = pick_valid_gps(sm, gps_services, now_mono=now_mono)
    gps_ok = gps is not None

    # 로컬 타임존 해석(앱 미사용자용). 인터넷 조회는 백그라운드 스레드로 실행해
    # 지하/오프라인 환경에서도 GPS 시계 동기화 루프가 지연되지 않게 한다.
    cur_prio = SOURCE_PRIORITY.get(current_source(params), 0)
    if cur_prio < SOURCE_PRIORITY["wifi"]:
      retry_interval = 30.0 if cur_prio == 0 else 300.0
      if now_mono - last_tz_attempt > retry_interval:
        last_tz_attempt = now_mono
        _start_wifi_tz_lookup(params, tz_lock, tz_state)
      if gps_ok and cur_prio < SOURCE_PRIORITY["gps"]:
        apply_timezone(timezone_from_gps(gps.longitude), "gps", params)

    # GPS fix가 잡히면 지체 없이 시스템 시계를 맞추고 곧바로 새 clocks를 발행한다.
    if not gps_ok:
      continue
    if now_mono - last_time_sync >= 1.0:
      last_time_sync = now_mono
      if set_time(gps_epoch):
        publish_clocks(pm)


if __name__ == "__main__":
  main()
