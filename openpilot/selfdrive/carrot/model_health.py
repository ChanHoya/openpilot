"""Automatic driving model health tracker and local persistence for Scarab/Cheddar diagnostics."""

from __future__ import annotations

import datetime
import json
import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from openpilot.selfdrive.carrot.drive_report import normalize_gear_shifter, resolve_reports_dir

MODEL_RUNTIME_FILENAME = "model_runtime.json"
MODEL_HEALTH_FILENAME = "model_health.json"
LONGITUDINAL_RUNTIME_FILENAME = "longitudinal_runtime.json"

DEFAULT_MIN_PASS_FRAMES = 100  # ~5s at 20 Hz
STARTUP_VALID_WARMUP_MAX_FRAMES = 40  # ~2s initial liveCalibration warmup before modelV2.valid becomes True
STARTUP_TIMING_WARMUP_FRAMES = 5  # initial cold-start GPU/OpenCL JIT frames excluded from >50ms overrun metrics
BUDGET_MS = 50.0
WARN_MEAN_MS = 40.0
MAX_DROP_WARN_PERC = 2.0

_RUNTIME_CACHE_TTL_S = 5.0


def resolve_model_health_dir(base_dir: str | Path | None = None) -> Path:
  return resolve_reports_dir(base_dir)


def short_checkpoint(checkpoint: str | None) -> str:
  raw = str(checkpoint or "").strip()
  if not raw:
    return "-"
  parts = [p for p in raw.split("/") if p]
  if len(parts) >= 2:
    head = parts[0][:8]
    tail = parts[-1]
    return f"{head}…/{tail}"
  if len(raw) > 16:
    return f"{raw[:8]}…{raw[-4:]}"
  return raw


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
  encoded = json.dumps(payload, ensure_ascii=False, indent=2)
  with open(tmp_path, "w", encoding="utf-8") as f:
    f.write(encoded)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp_path, path)
  return path


def _safe_read_json(path: Path) -> dict[str, Any]:
  if not path.is_file():
    return {}
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}
  except Exception:
    return {}


def _normalize_runtime(info: dict[str, Any] | None) -> dict[str, Any]:
  raw = info if isinstance(info, dict) else {}
  checkpoint = str(raw.get("checkpoint") or "").strip()
  cam = raw.get("camera_size")
  if isinstance(cam, (list, tuple)) and len(cam) == 2:
    camera_size = [int(cam[0]), int(cam[1])]
  else:
    camera_size = []
  affinity = raw.get("worker_affinity")
  if isinstance(affinity, (list, tuple)):
    worker_affinity = [int(x) for x in affinity]
  else:
    worker_affinity = []
  priority_raw = raw.get("worker_priority")
  worker_priority = int(priority_raw) if isinstance(priority_raw, (int, float)) and not isinstance(priority_raw, bool) else None
  long_mode_raw = raw.get("longitudinal_mode")
  long_mode = int(long_mode_raw) if isinstance(long_mode_raw, (int, float)) and not isinstance(long_mode_raw, bool) else 0
  long_mode = 1 if long_mode == 1 else 0
  long_label_default = "OP 1.0 순정(하이브리드)" if long_mode == 1 else "CarrotPilot"
  long_label = str(raw.get("longitudinal_mode_label") or "").strip() or long_label_default
  return {
    "model_name": str(raw.get("model_name") or "").strip(),
    "checkpoint": checkpoint,
    "checkpoint_short": str(raw.get("checkpoint_short") or short_checkpoint(checkpoint)),
    "backend": str(raw.get("backend") or "").strip(),
    "usbgpu": bool(raw.get("usbgpu", False)),
    "camera_size": camera_size,
    "camera_label": f"{camera_size[0]}x{camera_size[1]}" if len(camera_size) == 2 else "-",
    "worker_affinity": worker_affinity,
    "worker_priority": worker_priority,
    "started_ts": float(raw.get("started_ts") or 0.0),
    "longitudinal_mode": long_mode,
    "longitudinal_mode_label": long_label,
  }


def default_model_health(runtime: dict[str, Any] | None = None) -> dict[str, Any]:
  rt = _normalize_runtime(runtime)
  model_label = rt["model_name"] or "대기"
  return {
    "status": "WAIT",
    "status_label": "대기 중",
    "summary_ko": f"{model_label} 모델 추론 샘플을 기다리는 중입니다 (ONROAD 진입 시 자동 점검).",
    "updated_at": 0.0,
    "updated_text": "-",
    "min_pass_frames": DEFAULT_MIN_PASS_FRAMES,
    "frames_total": 0,
    "frames_parked": 0,
    "frames_moving": 0,
    "exec_ms_latest": 0.0,
    "exec_ms_mean": 0.0,
    "exec_ms_p95": 0.0,
    "exec_ms_max": 0.0,
    "exec_ms_max_all": 0.0,
    "over_50ms_count": 0,
    "frame_drop_perc_latest": 0.0,
    "frame_drop_perc_max": 0.0,
    "odom_frames": 0,
    "odom_valid_count": 0,
    "odom_valid_pct": 100.0,
    "pose_frames": 0,
    "pose_valid_count": 0,
    "pose_valid_pct": 100.0,
    "pose_posenet_ok_count": 0,
    "pose_posenet_ok_pct": 100.0,
    "non_finite_count": 0,
    "action_finite_ok": True,
    "model_valid_frames": 0,
    "model_valid_count": 0,
    "model_valid_pct": 100.0,
    "warmup_invalid_count": 0,
    "warmup_over_50ms_count": 0,
    "runtime": rt,
    "checks": [
      {"key": "timing", "label": "20Hz 추론 예산 (<50ms)", "status": "WAIT", "detail": "샘플 대기"},
      {"key": "overrun", "label": "50ms 초과 없음", "status": "WAIT", "detail": "샘플 대기"},
      {"key": "odom", "label": "Odometry 정상률", "status": "WAIT", "detail": "샘플 대기"},
      {"key": "pose", "label": "LivePose 정상률", "status": "WAIT", "detail": "샘플 대기"},
      {"key": "finite", "label": "출력 유한성 (NaN/Inf)", "status": "WAIT", "detail": "샘플 대기"},
    ],
  }


def write_model_runtime_info(info: dict[str, Any], base_dir: str | Path | None = None) -> Path:
  root = resolve_model_health_dir(base_dir)
  payload = _normalize_runtime(info)
  if payload["started_ts"] <= 0.0:
    payload["started_ts"] = time.time()
  return _atomic_write_json(root / MODEL_RUNTIME_FILENAME, payload)


def write_longitudinal_runtime_info(info: dict[str, Any], base_dir: str | Path | None = None) -> Path:
  root = resolve_model_health_dir(base_dir)
  raw = info if isinstance(info, dict) else {}
  mode = 1 if int(raw.get("longitudinal_mode") or 0) == 1 else 0
  label = str(raw.get("longitudinal_mode_label") or ("OP 1.0 순정(하이브리드)" if mode == 1 else "CarrotPilot")).strip()
  payload = {
    "longitudinal_mode": mode,
    "longitudinal_mode_label": label,
    "planner": str(raw.get("planner") or "").strip(),
    "started_ts": float(raw.get("started_ts") or time.time()),
  }
  return _atomic_write_json(root / LONGITUDINAL_RUNTIME_FILENAME, payload)


def _merge_longitudinal_runtime(rt: dict[str, Any], long_raw: dict[str, Any]) -> dict[str, Any]:
  if not long_raw:
    return rt
  out = dict(rt)
  mode = 1 if int(long_raw.get("longitudinal_mode") or 0) == 1 else 0
  out["longitudinal_mode"] = mode
  out["longitudinal_mode_label"] = str(
    long_raw.get("longitudinal_mode_label") or ("OP 1.0 순정(하이브리드)" if mode == 1 else "CarrotPilot")
  ).strip()
  return out


class ModelHealthStore:
  """Atomic local storage for model_runtime.json, longitudinal_runtime.json, and model_health.json."""

  def __init__(self, base_dir: str | Path | None = None):
    self.base_dir = resolve_model_health_dir(base_dir)
    self.runtime_path = self.base_dir / MODEL_RUNTIME_FILENAME
    self.long_runtime_path = self.base_dir / LONGITUDINAL_RUNTIME_FILENAME
    self.health_path = self.base_dir / MODEL_HEALTH_FILENAME
    self._lock = threading.Lock()

  def load_runtime(self) -> dict[str, Any]:
    with self._lock:
      rt = _normalize_runtime(_safe_read_json(self.runtime_path))
      long_raw = _safe_read_json(self.long_runtime_path)
    return _merge_longitudinal_runtime(rt, long_raw)

  def save_runtime(self, info: dict[str, Any]) -> Path:
    with self._lock:
      payload = _normalize_runtime(info)
      if payload["started_ts"] <= 0.0:
        payload["started_ts"] = time.time()
      return _atomic_write_json(self.runtime_path, payload)

  def save_health(self, snapshot: dict[str, Any]) -> Path:
    with self._lock:
      payload = dict(snapshot)
      payload.pop("report_id", None)
      return _atomic_write_json(self.health_path, payload)

  def load_health(self) -> dict[str, Any]:
    with self._lock:
      rt_base = _normalize_runtime(_safe_read_json(self.runtime_path))
      long_raw = _safe_read_json(self.long_runtime_path)
      rt = _merge_longitudinal_runtime(rt_base, long_raw)
      raw = _safe_read_json(self.health_path)
    if not raw or "frames_total" not in raw:
      return default_model_health(rt)
    snap = default_model_health(rt)
    snap.update(raw)
    health_rt = _normalize_runtime(raw.get("runtime"))
    if rt.get("model_name") and (
      not health_rt.get("model_name") or rt.get("started_ts", 0.0) >= health_rt.get("started_ts", 0.0)
    ):
      snap["runtime"] = rt
    else:
      snap["runtime"] = _merge_longitudinal_runtime(
        health_rt if health_rt.get("model_name") else rt,
        long_raw,
      )
    return snap


def _format_wall_time(ts: float) -> str:
  if ts <= 0.0:
    return "-"
  try:
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
  except Exception:
    return "-"


def _percentile(sorted_vals: list[float], q: float) -> float:
  if not sorted_vals:
    return 0.0
  idx = (len(sorted_vals) - 1) * max(0.0, min(1.0, q))
  lo = int(math.floor(idx))
  hi = int(math.ceil(idx))
  if lo == hi:
    return float(sorted_vals[lo])
  frac = idx - lo
  return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class ModelHealthTracker:
  """Rolling diagnostic evaluator for live driving model inference (run in UI process)."""

  def __init__(
    self,
    store: ModelHealthStore | None = None,
    window_size: int = 600,
    min_pass_frames: int = DEFAULT_MIN_PASS_FRAMES,
  ):
    self.store = store
    self.window_size = max(20, int(window_size))
    self.min_pass_frames = max(1, int(min_pass_frames))
    self._runtime_cache: dict[str, Any] = {}
    self._runtime_cache_t: float = -1e9
    self.reset()

  def reset(self) -> None:
    self._exec_window: deque[float] = deque(maxlen=self.window_size)
    self.frames_total = 0
    self.frames_parked = 0
    self.frames_moving = 0
    self.exec_ms_latest = 0.0
    self.exec_ms_max_all = 0.0
    self.over_50ms_count = 0
    self.frame_drop_perc_latest = 0.0
    self.frame_drop_perc_max = 0.0
    self.odom_frames = 0
    self.odom_valid_count = 0
    self.pose_frames = 0
    self.pose_valid_count = 0
    self.pose_posenet_ok_count = 0
    self.non_finite_count = 0
    self._seen_model_valid = False
    self.warmup_invalid_count = 0
    self.warmup_over_50ms_count = 0
    self.model_valid_frames = 0
    self.model_valid_count = 0
    self.first_wall_t = 0.0
    self.last_wall_t = 0.0

  def _load_runtime_cached(self, now_mono: float | None = None) -> dict[str, Any]:
    now = time.monotonic() if now_mono is None else float(now_mono)
    if self.store is None:
      return self._runtime_cache
    if not self._runtime_cache.get("model_name") or (now - self._runtime_cache_t) >= _RUNTIME_CACHE_TTL_S:
      self._runtime_cache = self.store.load_runtime()
      self._runtime_cache_t = now
    return self._runtime_cache

  def update(
    self,
    now_mono: float,
    model_v2: Any,
    *,
    model_valid: bool = True,
    camera_odometry: Any = None,
    odom_valid: bool | None = None,
    live_pose: Any = None,
    pose_valid: bool | None = None,
    gear: Any = "unknown",
    wall_t: float | None = None,
  ) -> dict[str, Any]:
    now_wall = time.time() if wall_t is None else float(wall_t)
    if self.first_wall_t <= 0.0:
      self.first_wall_t = now_wall
    self.last_wall_t = now_wall
    self._load_runtime_cached(now_mono)

    self.frames_total += 1
    gear_norm = normalize_gear_shifter(gear)
    if gear_norm in ("park", "neutral", "unknown"):
      self.frames_parked += 1
    else:
      self.frames_moving += 1

    raw_exec_s = float(getattr(model_v2, "modelExecutionTime", 0.0) or 0.0) if model_v2 is not None else 0.0
    exec_ms = raw_exec_s * 1000.0
    drop_perc = float(getattr(model_v2, "frameDropPerc", 0.0) or 0.0) if model_v2 is not None else 0.0

    action = getattr(model_v2, "action", None) if model_v2 is not None else None
    curv = float(getattr(action, "desiredCurvature", 0.0) or 0.0) if action is not None else 0.0
    accel = float(getattr(action, "desiredAcceleration", 0.0) or 0.0) if action is not None else 0.0

    finite_ok = (
      model_v2 is not None
      and math.isfinite(exec_ms)
      and exec_ms >= 0.0
      and math.isfinite(drop_perc)
      and math.isfinite(curv)
      and math.isfinite(accel)
    )
    if not finite_ok:
      self.non_finite_count += 1

    is_model_valid = bool(model_valid)
    if is_model_valid:
      self._seen_model_valid = True
    if not is_model_valid and not self._seen_model_valid and self.warmup_invalid_count < STARTUP_VALID_WARMUP_MAX_FRAMES:
      self.warmup_invalid_count += 1
    else:
      self.model_valid_frames += 1
      if is_model_valid:
        self.model_valid_count += 1

    if math.isfinite(exec_ms) and exec_ms >= 0.0:
      self.exec_ms_latest = exec_ms
      if self.frames_total <= STARTUP_TIMING_WARMUP_FRAMES and exec_ms >= BUDGET_MS:
        self.warmup_over_50ms_count += 1
      else:
        self._exec_window.append(exec_ms)
        if exec_ms > self.exec_ms_max_all:
          self.exec_ms_max_all = exec_ms
        if exec_ms >= BUDGET_MS:
          self.over_50ms_count += 1

    if math.isfinite(drop_perc) and drop_perc >= 0.0:
      self.frame_drop_perc_latest = drop_perc
      if drop_perc > self.frame_drop_perc_max:
        self.frame_drop_perc_max = drop_perc

    if odom_valid is not None or camera_odometry is not None:
      self.odom_frames += 1
      if odom_valid is None:
        odom_valid = True
      if bool(odom_valid):
        self.odom_valid_count += 1

    if pose_valid is not None or live_pose is not None:
      self.pose_frames += 1
      if pose_valid is None:
        pose_valid = True
      inputs_ok = bool(getattr(live_pose, "inputsOK", True)) if live_pose is not None else True
      sensors_ok = bool(getattr(live_pose, "sensorsOK", True)) if live_pose is not None else True
      posenet_ok = bool(getattr(live_pose, "posenetOK", True)) if live_pose is not None else True
      if bool(pose_valid) and inputs_ok and sensors_ok and posenet_ok:
        self.pose_valid_count += 1
      if bool(pose_valid) and posenet_ok:
        self.pose_posenet_ok_count += 1

    return self.snapshot(wall_t=now_wall, now_mono=now_mono)

  def snapshot(self, wall_t: float | None = None, *, now_mono: float | None = None) -> dict[str, Any]:
    rt = dict(self._load_runtime_cached(now_mono))
    updated_at = self.last_wall_t if self.last_wall_t > 0.0 else (0.0 if wall_t is None else float(wall_t))

    if self.frames_total == 0:
      snap = default_model_health(rt)
      snap["min_pass_frames"] = self.min_pass_frames
      return snap

    win = sorted(self._exec_window)
    exec_mean = (sum(win) / len(win)) if win else 0.0
    exec_p95 = _percentile(win, 0.95)
    exec_max_win = max(win) if win else 0.0
    exec_max = max(exec_max_win, self.exec_ms_max_all)

    odom_pct = (self.odom_valid_count * 100.0 / self.odom_frames) if self.odom_frames > 0 else 100.0
    pose_pct = (self.pose_valid_count * 100.0 / self.pose_frames) if self.pose_frames > 0 else 100.0
    posenet_pct = (self.pose_posenet_ok_count * 100.0 / self.pose_frames) if self.pose_frames > 0 else 100.0
    model_valid_pct = (self.model_valid_count * 100.0 / self.model_valid_frames) if self.model_valid_frames > 0 else 100.0
    action_finite_ok = self.non_finite_count == 0

    enough_samples = self.frames_total >= self.min_pass_frames
    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    if not action_finite_ok:
      fail_reasons.append(f"비정상 출력 {self.non_finite_count}회")
    if self.frames_total >= 20 and exec_p95 >= BUDGET_MS:
      fail_reasons.append(f"p95 추론 {exec_p95:.1f}ms ≥ 50ms")
    if enough_samples and self.model_valid_frames >= 20 and model_valid_pct < 90.0:
      fail_reasons.append(f"모델 유효율 {model_valid_pct:.1f}%")
    if enough_samples and self.odom_frames >= 20 and odom_pct < 90.0:
      fail_reasons.append(f"Odometry 정상률 {odom_pct:.1f}%")

    if self.over_50ms_count > 0:
      warn_reasons.append(f"50ms 초과 {self.over_50ms_count}회")
    elif exec_max >= BUDGET_MS:
      warn_reasons.append(f"최대 추론 {exec_max:.1f}ms")
    if exec_mean >= WARN_MEAN_MS:
      warn_reasons.append(f"평균 추론 {exec_mean:.1f}ms")
    if self.frame_drop_perc_max > MAX_DROP_WARN_PERC:
      warn_reasons.append(f"드롭 {self.frame_drop_perc_max:.1f}%")
    if self.model_valid_frames >= 20 and model_valid_pct < 98.0:
      warn_reasons.append(f"모델 유효율 {model_valid_pct:.1f}%")
    if self.odom_frames >= 20 and odom_pct < 98.0:
      warn_reasons.append(f"Odometry {odom_pct:.1f}%")
    if self.pose_frames >= 20 and pose_pct < 95.0:
      warn_reasons.append(f"LivePose {pose_pct:.1f}%")

    model_tag = rt.get("model_name") or "내부 모델"
    if fail_reasons:
      status = "FAIL"
      status_label = "이상 (FAIL)"
      summary_ko = f"{model_tag} 이상 감지: " + ", ".join(fail_reasons)
    elif not enough_samples:
      status = "CHECKING"
      status_label = "점검 중"
      summary_ko = f"{model_tag} 실시간 점검 중 ({self.frames_total}/{self.min_pass_frames} 프레임)"
    elif warn_reasons:
      status = "WARN"
      status_label = "주의 (WARN)"
      summary_ko = f"{model_tag} 주의 항목: " + ", ".join(warn_reasons)
    else:
      status = "PASS"
      status_label = "정상 (PASS)"
      summary_ko = (
        f"{model_tag} 정상 동작 · 평균 {exec_mean:.1f}ms / 최대 {exec_max:.1f}ms · "
        f"50ms 초과 {self.over_50ms_count}회"
      )

    checks = [
      {
        "key": "timing",
        "label": "20Hz 추론 예산 (<50ms)",
        "status": "FAIL" if (self.frames_total >= 20 and exec_p95 >= BUDGET_MS) else ("WARN" if exec_mean >= WARN_MEAN_MS else "PASS"),
        "detail": f"평균 {exec_mean:.1f}ms · p95 {exec_p95:.1f}ms",
      },
      {
        "key": "overrun",
        "label": "50ms 초과 없음",
        "status": "WARN" if self.over_50ms_count > 0 else "PASS",
        "detail": f"{self.over_50ms_count}회 (최대 {exec_max:.1f}ms)",
      },
      {
        "key": "odom",
        "label": "Odometry 정상률",
        "status": (
          "WAIT" if self.odom_frames == 0 else
          "FAIL" if (enough_samples and self.odom_frames >= 20 and odom_pct < 90.0) else
          "WARN" if (self.odom_frames >= 20 and odom_pct < 98.0) else "PASS"
        ),
        "detail": f"{odom_pct:.1f}% ({self.odom_valid_count}/{self.odom_frames})" if self.odom_frames else "미수신",
      },
      {
        "key": "pose",
        "label": "LivePose 정상률",
        "status": (
          "WAIT" if self.pose_frames == 0 else
          "WARN" if (self.pose_frames >= 20 and pose_pct < 95.0) else "PASS"
        ),
        "detail": f"{pose_pct:.1f}% ({self.pose_valid_count}/{self.pose_frames})" if self.pose_frames else "미수신",
      },
      {
        "key": "finite",
        "label": "출력 유한성 (NaN/Inf)",
        "status": "PASS" if action_finite_ok else "FAIL",
        "detail": "정상 (오류 0회)" if action_finite_ok else f"오류 {self.non_finite_count}회",
      },
    ]

    return {
      "status": status,
      "status_label": status_label,
      "summary_ko": summary_ko,
      "updated_at": round(updated_at, 3),
      "updated_text": _format_wall_time(updated_at),
      "min_pass_frames": self.min_pass_frames,
      "frames_total": self.frames_total,
      "frames_parked": self.frames_parked,
      "frames_moving": self.frames_moving,
      "exec_ms_latest": round(self.exec_ms_latest, 2),
      "exec_ms_mean": round(exec_mean, 2),
      "exec_ms_p95": round(exec_p95, 2),
      "exec_ms_max": round(exec_max, 2),
      "exec_ms_max_all": round(self.exec_ms_max_all, 2),
      "over_50ms_count": self.over_50ms_count,
      "frame_drop_perc_latest": round(self.frame_drop_perc_latest, 2),
      "frame_drop_perc_max": round(self.frame_drop_perc_max, 2),
      "odom_frames": self.odom_frames,
      "odom_valid_count": self.odom_valid_count,
      "odom_valid_pct": round(odom_pct, 1),
      "pose_frames": self.pose_frames,
      "pose_valid_count": self.pose_valid_count,
      "pose_valid_pct": round(pose_pct, 1),
      "pose_posenet_ok_count": self.pose_posenet_ok_count,
      "pose_posenet_ok_pct": round(posenet_pct, 1),
      "non_finite_count": self.non_finite_count,
      "action_finite_ok": action_finite_ok,
      "model_valid_frames": self.model_valid_frames,
      "model_valid_count": self.model_valid_count,
      "model_valid_pct": round(model_valid_pct, 1),
      "warmup_invalid_count": self.warmup_invalid_count,
      "warmup_over_50ms_count": self.warmup_over_50ms_count,
      "runtime": rt,
      "checks": checks,
    }
