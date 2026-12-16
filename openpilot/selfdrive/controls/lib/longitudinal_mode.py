"""Session longitudinal mode selection and safety gating for CarrotPilot vs openpilot 1.0 hybrid."""

from __future__ import annotations

import math
from typing import Any

from openpilot.common.params import Params

LONGITUDINAL_MODE_PARAM = "LongitudinalControlMode"
LONGITUDINAL_MODE_CARROT = 0
LONGITUDINAL_MODE_STOCK_10 = 1

_GEAR_INT_MAP = {
  0: "unknown",
  1: "park",
  2: "drive",
  3: "neutral",
  4: "reverse",
  5: "low",
  6: "eco",
  7: "sport",
  8: "manumatic",
  9: "brake",
}


def normalize_gear(gear: Any) -> str:
  if gear is None:
    return "unknown"
  raw = getattr(gear, "raw", gear)
  if isinstance(raw, int) and not isinstance(raw, bool):
    return _GEAR_INT_MAP.get(raw, "unknown")
  s = str(gear).strip().lower()
  if "." in s:
    s = s.rsplit(".", 1)[-1]
  return s or "unknown"


def read_longitudinal_mode(params: Params | None = None) -> int:
  try:
    p = params if params is not None else Params()
    val = int(p.get_int(LONGITUDINAL_MODE_PARAM))
    return LONGITUDINAL_MODE_STOCK_10 if val == LONGITUDINAL_MODE_STOCK_10 else LONGITUDINAL_MODE_CARROT
  except Exception:
    return LONGITUDINAL_MODE_CARROT


def longitudinal_mode_label(mode: int) -> str:
  return "OP 1.0 순정(하이브리드)" if int(mode) == LONGITUDINAL_MODE_STOCK_10 else "CarrotPilot"


def can_switch_longitudinal_mode(*, started: bool, engaged: bool, gear: Any, v_ego: float) -> tuple[bool, str]:
  """Allow mode switching only offroad or while onroad in Park (P), standstill, and disengaged."""
  if not started:
    return True, ""
  if engaged:
    return False, "주행 보조(크루즈) 해제 후 주차(P) 상태에서 전환할 수 있습니다."
  gear_norm = normalize_gear(gear)
  try:
    speed = float(v_ego)
  except (TypeError, ValueError):
    speed = float("nan")
  if gear_norm != "park" or not math.isfinite(speed) or abs(speed) >= 0.1:
    return False, "안전을 위해 기어 P(주차) 완전 정차 상태에서만 전환할 수 있습니다."
  return True, ""
