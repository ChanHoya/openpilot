"""AutoTuner server feature: Extracts driving telemetry and parameter domain knowledge for AI-driven autotuning."""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from typing import Any

from aiohttp import web

from openpilot.cereal import log as capnp_log
from ...drive_report import (
  DriveReportStore,
  HARD_BRAKE_COOLDOWN_S,
  HARD_BRAKE_MIN_DURATION_S,
  HARD_BRAKE_MIN_ONSET_SPEED_MPS,
  HARD_BRAKE_THRESHOLD,
  MOVING_SPEED_MPS,
  _allocate_percentages,
  _clamp,
  _grade_from_score,
  format_duration_ko,
  normalize_gear_shifter,
)
from ...model_health import ModelHealthStore
from ..config import DASHCAM_ROOT
from ..services.param_changes import append_param_change
from ..services.params import HAS_PARAMS, Params, clamp_numeric, get_param_values, set_param_value
from ..services.settings import get_settings_cached
from .dashcam.catalog import build_routes, route_time_bounds
from .dashcam.paths import route_name, segment_index
from .dashcam.report import _decompress, _pick_log_file

DOWN_SAMPLE_HZ = 5.0  # 5Hz downsampled telemetry for prompt payload
MAX_TELEMETRY_POINTS = 300  # Max points across sampled segments for fast LLM response
MAX_SAMPLED_SEGMENTS = 8
AI_CONFIG_PARAM_KEY = "CarrotAiConfig"


def _extract_telemetry_from_log(log_path: str) -> list[dict[str, Any]]:
  """Parses a log file and extracts downsampled driving state frames."""
  dat = _decompress(log_path)
  events = list(capnp_log.Event.read_multiple_bytes(dat))

  frames: list[dict[str, Any]] = []
  curr_cs = None
  curr_rs = None
  curr_lp = None
  curr_cc = None
  curr_cm = None
  curr_sd = None
  curr_ctrl = None
  curr_dm = None
  last_sample_t = -1.0
  sample_interval = 1.0 / DOWN_SAMPLE_HZ

  for evt in events:
    try:
      which = evt.which()
      if which == "carState":
        curr_cs = evt.carState
      elif which == "radarState":
        curr_rs = evt.radarState
      elif which == "longitudinalPlan":
        curr_lp = evt.longitudinalPlan
      elif which == "carControl":
        curr_cc = evt.carControl
      elif which == "carrotMan":
        curr_cm = evt.carrotMan
      elif which == "selfdriveState":
        curr_sd = evt.selfdriveState
      elif which == "controlsState":
        curr_ctrl = evt.controlsState
      elif which == "drivingModelData":
        curr_dm = evt.drivingModelData

      t_now = evt.logMonoTime * 1e-9
      if last_sample_t < 0 or (t_now - last_sample_t >= sample_interval):
        if curr_cs is not None:
          v_ego = float(getattr(curr_cs, "vEgo", 0.0)) * 3.6  # km/h
          a_ego = float(getattr(curr_cs, "aEgo", 0.0))  # m/s^2
          gas_pressed = bool(getattr(curr_cs, "gasPressed", False))
          brake_pressed = bool(getattr(curr_cs, "brakePressed", False))
          steering_pressed = bool(getattr(curr_cs, "steeringPressed", False))
          standstill = bool(getattr(curr_cs, "standstill", False))
          steer_angle = float(getattr(curr_cs, "steeringAngleDeg", 0.0))
          gear = normalize_gear_shifter(getattr(curr_cs, "gearShifter", None))

          # Target plan
          a_target = 0.0
          long_source = ""
          desired_distance = 0.0
          t_follow = 0.0
          if curr_lp is not None:
            if hasattr(curr_lp, "aTarget"):
              a_target = float(curr_lp.aTarget)
            elif hasattr(curr_lp, "accels") and len(curr_lp.accels) > 0:
              a_target = float(curr_lp.accels[0])
            raw_src = getattr(curr_lp, "longitudinalPlanSource", "")
            long_source = str(raw_src).rsplit(".", 1)[-1] if raw_src else ""
            desired_distance = float(getattr(curr_lp, "desiredDistance", 0.0) or 0.0)
            t_follow = float(getattr(curr_lp, "tFollow", 0.0) or 0.0)

          # Actuator & engage state
          a_cmd = 0.0
          steer_torque = 0.0
          desired_steer_angle = 0.0
          actuators_curvature = 0.0
          lat_active = False
          long_active = False
          cc_enabled = False
          if curr_cc is not None:
            cc_enabled = bool(getattr(curr_cc, "enabled", False))
            lat_active = bool(getattr(curr_cc, "latActive", False))
            long_active = bool(getattr(curr_cc, "longActive", False))
            actuators = getattr(curr_cc, "actuators", None)
            if actuators is not None:
              a_cmd = float(getattr(actuators, "accel", 0.0))
              steer_torque = float(getattr(actuators, "steer", getattr(actuators, "torque", 0.0)))
              desired_steer_angle = float(getattr(actuators, "steeringAngleDeg", getattr(actuators, "steerAngleDeg", 0.0)))
              actuators_curvature = float(getattr(actuators, "curvature", 0.0) or 0.0)

          sd_enabled = bool(getattr(curr_sd, "enabled", False)) if curr_sd is not None else False
          enabled = bool(sd_enabled or cc_enabled or lat_active or long_active)

          curvature = actuators_curvature
          lat_type = ""
          lat_saturated = False
          if curr_ctrl is not None:
            ctrl_curv = getattr(curr_ctrl, "curvature", None)
            if ctrl_curv is not None and math.isfinite(float(ctrl_curv)):
              curvature = float(ctrl_curv)
            lat_state = getattr(curr_ctrl, "lateralControlState", None)
            if lat_state is not None:
              try:
                lat_which = str(lat_state.which())
              except Exception:
                lat_which = ""
              if "angle" in lat_which.lower():
                lat_type = "angle"
                angle_state = getattr(lat_state, "angleState", None)
                lat_saturated = bool(getattr(angle_state, "saturated", False)) if angle_state is not None else False
              elif "torque" in lat_which.lower():
                lat_type = "torque"
                torque_state = getattr(lat_state, "torqueState", None)
                lat_saturated = bool(getattr(torque_state, "saturated", False)) if torque_state is not None else False
              elif "pid" in lat_which.lower():
                lat_type = "pid"
                pid_state = getattr(lat_state, "pidState", None)
                lat_saturated = bool(getattr(pid_state, "saturated", False)) if pid_state is not None else False

          desired_curvature = 0.0
          lane_offset = None
          if curr_dm is not None:
            dm_action = getattr(curr_dm, "action", None)
            if dm_action is not None:
              raw_dcurv = float(getattr(dm_action, "desiredCurvature", 0.0) or 0.0)
              if math.isfinite(raw_dcurv):
                desired_curvature = raw_dcurv
            llm = getattr(curr_dm, "laneLineMeta", None)
            if llm is not None:
              left_p = float(getattr(llm, "leftProb", 0.0) or 0.0)
              right_p = float(getattr(llm, "rightProb", 0.0) or 0.0)
              if left_p >= 0.5 and right_p >= 0.5:
                left_y = float(getattr(llm, "leftY", 0.0) or 0.0)
                right_y = float(getattr(llm, "rightY", 0.0) or 0.0)
                if math.isfinite(left_y) and math.isfinite(right_y):
                  lane_offset = round((left_y + right_y) * 0.5, 3)

          # Lead radar information
          has_lead = False
          d_rel = 0.0
          v_lead = 0.0
          a_lead = 0.0
          j_lead = 0.0
          if curr_rs is not None:
            lead_one = getattr(curr_rs, "leadOne", None)
            if lead_one and getattr(lead_one, "status", False):
              has_lead = True
              d_rel = float(getattr(lead_one, "dRel", 0.0))
              v_lead = float(getattr(lead_one, "vLead", 0.0)) * 3.6  # km/h
              a_lead = float(getattr(lead_one, "aLeadK", getattr(lead_one, "aLead", 0.0)))  # m/s^2
              j_lead = float(getattr(lead_one, "jLead", 0.0))  # m/s^3

          # CarrotMan & LongitudinalPlan target speeds
          desired_speed = 0.0
          desired_source = ""
          v_turn_speed = 0
          active_carrot = 0
          x_dist_to_turn = 0
          if curr_cm is not None:
            desired_speed = float(getattr(curr_cm, "desiredSpeed", 0.0))
            desired_source = str(getattr(curr_cm, "desiredSource", "") or "")
            v_turn_speed = int(getattr(curr_cm, "vTurnSpeed", 0))
            active_carrot = int(getattr(curr_cm, "activeCarrot", 0))
            x_dist_to_turn = int(getattr(curr_cm, "xDistToTurn", 0))

          cruise_target = 0.0
          if curr_lp is not None:
            cruise_target = float(getattr(curr_lp, "cruiseTarget", 0.0))

          frames.append({
            "t": round(t_now, 2),
            "vEgo": round(v_ego, 1),
            "aEgo": round(a_ego, 2),
            "aTarget": round(a_target, 2),
            "aCmd": round(a_cmd, 2),
            "gas": gas_pressed,
            "brake": brake_pressed,
            "steer": steering_pressed,
            "standstill": standstill,
            "gear": gear,
            "enabled": enabled,
            "latActive": lat_active,
            "longActive": long_active,
            "hasLead": has_lead,
            "dRel": round(d_rel, 1),
            "vLead": round(v_lead, 1),
            "aLead": round(a_lead, 2),
            "jLead": round(j_lead, 2),
            "steerAngle": round(steer_angle, 1),
            "desiredSteerAngle": round(desired_steer_angle, 1),
            "steerTorque": round(steer_torque, 2),
            "curvature": round(curvature, 6),
            "desiredCurvature": round(desired_curvature, 6),
            "latType": lat_type,
            "latSaturated": lat_saturated,
            "longSource": long_source,
            "desiredDistance": round(desired_distance, 2),
            "tFollow": round(t_follow, 2),
            "laneOffset": lane_offset,
            "desiredSpeed": round(desired_speed, 1),
            "desiredSource": desired_source,
            "vTurnSpeed": v_turn_speed,
            "cruiseTarget": round(cruise_target, 1),
            "activeCarrot": active_carrot,
            "xDistToTurn": x_dist_to_turn,
          })
          last_sample_t = t_now
    except Exception:
      pass

  return frames


def _detect_key_episodes(frames: list[dict[str, Any]], include_driver_override: bool = False) -> list[dict[str, Any]]:
  """Detects notable events such as harsh catch-up acceleration, harsh braking, steering tracking errors, and driver overrides."""
  episodes: list[dict[str, Any]] = []

  for i in range(1, len(frames)):
    f_prev = frames[i - 1]
    f = frames[i]

    # Episode 1: Departure start (standstill -> moving with lead)
    if f_prev["standstill"] and not f["standstill"] and f["hasLead"]:
      episodes.append({
        "type": "departure_start",
        "t": f["t"],
        "vEgo": f["vEgo"],
        "dRel": f["dRel"],
        "vLead": f["vLead"],
        "aTarget": f["aTarget"],
        "aCmd": f["aCmd"],
        "isOverride": False,
        "description": f"정차 후 출발: vEgo={f['vEgo']}km/h, dRel={f['dRel']}m, aTarget={f['aTarget']}m/s^2",
      })

    # Episode 2: Harsh catch-up acceleration spike (aTarget > 1.4 m/s^2 when following lead)
    if f["hasLead"] and f["aTarget"] >= 1.4 and not f["gas"]:
      episodes.append({
        "type": "harsh_catchup_accel",
        "t": f["t"],
        "vEgo": f["vEgo"],
        "dRel": f["dRel"],
        "aTarget": f["aTarget"],
        "aCmd": f["aCmd"],
        "jLead": f["jLead"],
        "isOverride": False,
        "description": f"선행차 추종 급가속 피크: aTarget={f['aTarget']}m/s^2, aCmd={f['aCmd']}m/s^2, jLead={f['jLead']}",
      })

    # Episode 3: Harsh deceleration (aTarget < -1.8 m/s^2 or aEgo < -2.0 m/s^2)
    if (f["aTarget"] <= -1.8 or f["aEgo"] <= -2.0) and not f["brake"]:
      episodes.append({
        "type": "harsh_decel",
        "t": f["t"],
        "vEgo": f["vEgo"],
        "dRel": f["dRel"] if f["hasLead"] else 0,
        "aEgo": f["aEgo"],
        "aTarget": f["aTarget"],
        "isOverride": False,
        "description": f"급감속/급제동 발생: aTarget={f['aTarget']}m/s^2, aEgo={f['aEgo']}m/s^2",
      })

    # Episode 4: Steering tracking error (|desired - actual| > 3.0 deg at speed > 30 km/h)
    steer_err = abs(f["desiredSteerAngle"] - f["steerAngle"])
    if f["vEgo"] >= 30.0 and steer_err >= 3.0 and not f["steer"]:
      episodes.append({
        "type": "steering_tracking_error",
        "t": f["t"],
        "vEgo": f["vEgo"],
        "steerAngle": f["steerAngle"],
        "desiredSteerAngle": f["desiredSteerAngle"],
        "steerTorque": f["steerTorque"],
        "isOverride": False,
        "description": f"조향 추종 오차({steer_err:.1f}deg): 목표={f['desiredSteerAngle']}deg, 실제={f['steerAngle']}deg, 토크={f['steerTorque']}",
      })

    # Episode 5: Curve deceleration mismatch
    # (High steer angle with vTurnSpeed indicating curve deceleration, but desiredSpeed did not decelerate or source != 'vturn')
    steer_mag = max(abs(f["steerAngle"]), abs(f["desiredSteerAngle"]))
    v_turn_mag = abs(f.get("vTurnSpeed", 0))
    des_speed = f.get("desiredSpeed", 0.0)
    des_src = f.get("desiredSource", "")
    if f["vEgo"] >= 30.0 and steer_mag >= 15.0 and 0 < v_turn_mag < (f["vEgo"] - 5.0):
      if des_speed >= (f["vEgo"] - 1.0) or des_src != "vturn":
        episodes.append({
          "type": "curve_speed_mismatch",
          "t": f["t"],
          "vEgo": f["vEgo"],
          "steerAngle": f["steerAngle"],
          "desiredSteerAngle": f["desiredSteerAngle"],
          "vTurnSpeed": f.get("vTurnSpeed", 0),
          "desiredSpeed": des_speed,
          "desiredSource": des_src,
          "cruiseTarget": f.get("cruiseTarget", 0.0),
          "isOverride": False,
          "description": (
            f"코너 감속 불일치/미반영: 차속={f['vEgo']}km/h, 조향={f['steerAngle']}deg, "
            f"vTurn계산={f.get('vTurnSpeed')}km/h, 최종목표={des_speed}km/h(소스='{des_src}')"
          ),
        })

    # Optional: Driver Manual Override Episodes (Driver Discomfort Feedback)
    if include_driver_override:
      # Driver Brake Override (e.g. driver intervened because automated decel was too late or accel was aggressive)
      if f["brake"] and not f_prev["brake"] and f["vEgo"] >= 5.0:
        episodes.append({
          "type": "driver_brake_override",
          "t": f["t"],
          "vEgo": f["vEgo"],
          "dRel": f["dRel"] if f["hasLead"] else 0,
          "aTarget": f_prev["aTarget"],
          "aEgo": f["aEgo"],
          "isOverride": True,
          "overrideType": "brake",
          "description": f"운전자 브레이크 수동개입 (자동 가속/감속 불만): vEgo={f['vEgo']}km/h, 직전 aTarget={f_prev['aTarget']}m/s^2, dRel={f['dRel']}m",
        })

      # Driver Gas Override (e.g. driver intervened because departure/follow acceleration was sluggish)
      if f["gas"] and not f_prev["gas"] and f["vEgo"] <= 80.0:
        episodes.append({
          "type": "driver_gas_override",
          "t": f["t"],
          "vEgo": f["vEgo"],
          "dRel": f["dRel"] if f["hasLead"] else 0,
          "vLead": f["vLead"] if f["hasLead"] else 0,
          "aTarget": f_prev["aTarget"],
          "isOverride": True,
          "overrideType": "gas",
          "description": f"운전자 가속페달 수동개입 (출발 굼뜸/거리 벌어짐 불만): vEgo={f['vEgo']}km/h, 직전 aTarget={f_prev['aTarget']}m/s^2, dRel={f['dRel']}m",
        })

      # Driver Steer Override (e.g. driver manually corrected steering due to lane drift or curve deviation)
      if f["steer"] and not f_prev["steer"] and f["vEgo"] >= 20.0:
        episodes.append({
          "type": "driver_steer_override",
          "t": f["t"],
          "vEgo": f["vEgo"],
          "steerAngle": f["steerAngle"],
          "desiredSteerAngle": f["desiredSteerAngle"],
          "isOverride": True,
          "overrideType": "steer",
          "description": f"운전자 조향 핸들 수동개입 (차선 쏠림/곡률 추종 보정): vEgo={f['vEgo']}km/h, 오차={abs(f['desiredSteerAngle'] - f['steerAngle']):.1f}deg",
        })

  # Limit max episodes to avoid blowing up prompt token size
  if len(episodes) > 30:
    step = len(episodes) // 30
    episodes = episodes[::step]

  return episodes


def _extract_all_frames_sync(folders: list[str]) -> list[dict[str, Any]]:
  """Helper to extract frames across folder paths synchronously in a thread."""
  all_frames: list[dict[str, Any]] = []
  for seg_folder in folders:
    full_seg_path = os.path.join(DASHCAM_ROOT, seg_folder) if not os.path.isabs(seg_folder) else seg_folder
    if not os.path.isdir(full_seg_path):
      continue

    picked = _pick_log_file(full_seg_path, prefer_rlog=False)
    if not picked:
      continue
    path, _ = picked
    try:
      frames = _extract_telemetry_from_log(path)
      all_frames.extend(frames)
    except Exception:
      pass
  return all_frames


CORE_CONTROL_SOURCE_CODE = """# === CarrotPilot Core Speed Arbitration & Turn Deceleration Logic ===
# 1. Cruise & Deceleration Arbitration (openpilot/selfdrive/carrot/carrot_functions.py):
#    v_cruise_kph = self.cruise_eco_control(v_ego_cluster_kph, v_cruise_kph)
#    v_cruise_kph, atc_active = self._update_carrot_man(sm, v_ego_kph, v_cruise_kph)
#    Inside _update_carrot_man:
#      v_cruise_kph = min(v_cruise_kph, carrot_man.desiredSpeed)
#    * RULE: The lowest speed ALWAYS wins via min(). Deceleration from carrot_man.desiredSpeed
#      strictly overrides cruise target. There is NO control contention between Eco and Curve deceleration.

# 2. Turn Speed Source Selection (openpilot/selfdrive/carrot/carrot_serv.py):
#    TurnSpeedControlMode: 0=Not used, 1=Vision(vturn), 2=Vision+Route(TBT), 3=Route(always)
#    if self.turnSpeedControlMode in [1, 2]:
#      speed_n_sources.append((max(abs(vturn_speed), self.autoCurveSpeedLowerLimit), "vturn"))
#    route_speed = max(route_speed * self.mapTurnSpeedFactor, self.autoCurveSpeedLowerLimit)
#    if self.turnSpeedControlMode == 2:
#      if -500 < self.xDistToTurn < 500: speed_n_sources.append((route_speed, "route"))
#    elif self.turnSpeedControlMode in [3, 4]:
#      speed_n_sources.append((route_speed, "route"))
#    model_turn_speed = max(sm['modelV2'].meta.modelTurnSpeed, self.autoCurveSpeedLowerLimit)
#    if model_turn_speed < 200 and abs(vturn_speed) < 120:
#      speed_n_sources.append((model_turn_speed, "model"))
#    desired_speed, source = min(speed_n_sources, key=lambda x: x[0])
#    * RULE: If TurnSpeedControlMode is 3, 'vturn' is completely excluded from speed_n_sources!
#      Vision curve deceleration is disabled, relying solely on navigation route.

# 3. Cruise Eco Control (openpilot/selfdrive/carrot/carrot_functions.py):
#    if self.eco_over_speed > 0:
#      if self.eco_target_speed == 0 and v_ego_kph + 3 < v_cruise_kph:
#        self.eco_target_speed = v_cruise_kph
#      if self.eco_target_speed != 0:
#        v_cruise_kph_apply = self.eco_target_speed + self.eco_over_speed  # (+2 km/h)
#    * RULE: Eco mode only boosts cruise target (+2 km/h) on open roads when v_ego < set - 3.
#      It never prevents or delays braking when desiredSpeed < set_speed due to min() arbitration.

# 4. Longitudinal Control Mode Selection (LongitudinalControlMode):
#    0 = CarrotPilot longitudinal controller (uses CruiseMaxVals*, DynamicTFollow, TFollowGap*,
#        AChangeCostStarting, StoppingAccel, StopDistanceCarrot, LeadAccelResponse).
#    1 = openpilot 1.0 stock longitudinal + Korean speed camera/bump cap (hybrid).
#    * RULE: When LongitudinalControlMode == 1, Carrot-only longitudinal parameters have no effect
#      because stock openpilot 1.0 longitudinal planning/control handles throttle and braking.
"""


def _percentile(values: list[float], q: float) -> float:
  if not values:
    return 0.0
  ordered = sorted(values)
  idx = (len(ordered) - 1) * max(0.0, min(1.0, q))
  lo = int(math.floor(idx))
  hi = int(math.ceil(idx))
  if lo == hi:
    return float(ordered[lo])
  frac = idx - lo
  return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _compact_drive_report(report: dict[str, Any]) -> dict[str, Any]:
  compact = {
    "report_id": report.get("report_id", ""),
    "time_range_label": report.get("time_range_label", ""),
    "vehicle_name": report.get("vehicle_name", ""),
    "started_at": report.get("started_at", 0.0),
    "ended_at": report.get("ended_at", 0.0),
    "distance_km": report.get("distance_km", 0.0),
    "duration_s": report.get("duration_s", 0.0),
    "duration_text": report.get("duration_text", ""),
    "score": report.get("score", 0),
    "grade": report.get("grade", ""),
    "ratios": dict(report.get("ratios") or {}),
    "speed": dict(report.get("speed") or {}),
    "hard_brakes": dict(report.get("hard_brakes") or {}),
    "deductions": list(report.get("deductions") or []),
    "controls": dict(report.get("controls") or {}),
  }
  if isinstance(report.get("control_precision"), dict):
    compact["control_precision"] = dict(report["control_precision"])
  return compact


def _find_matched_drive_report(
  selected_folders: list[str],
  store: DriveReportStore | None = None,
) -> dict[str, Any] | None:
  if not selected_folders:
    return None
  try:
    seg_start, seg_end = route_time_bounds(selected_folders)
  except Exception:
    return None
  if seg_start <= 0 and seg_end <= 0:
    return None
  if seg_end < seg_start:
    seg_end = seg_start

  # Pre-NTP boot segments can record an early wall clock timestamp before GPS/NTP sync,
  # inflating (seg_end - seg_start) across hours. Clamp start to end-anchored segment span.
  expected_seg_span = max(len(selected_folders) * 90.0, 300.0) + 300.0
  seg_true_start = (
    max(0.0, float(seg_end) - max(len(selected_folders), 1) * 65.0)
    if (seg_end - seg_start) > expected_seg_span
    else float(seg_start)
  )
  seg_end_f = float(seg_end)

  try:
    report_store = store or DriveReportStore()
    reports = report_store.list_reports(limit=50, include_full=True)
  except Exception:
    return None

  best_overlap_key: tuple[int, float, float] | None = None
  best_overlap_report: dict[str, Any] | None = None
  best_nearby_dist = 1e18
  best_nearby_report: dict[str, Any] | None = None
  seg_mid = 0.5 * (seg_true_start + seg_end_f)

  for rep in reports:
    if not isinstance(rep, dict) or not rep.get("report_id"):
      continue
    rep_start = float(rep.get("started_at") or 0.0)
    rep_end = float(rep.get("ended_at") or 0.0)
    if rep_start <= 0.0 and rep_end <= 0.0:
      continue
    if rep_end < rep_start:
      rep_end = rep_start

    # Pre-NTP report start fix: if (rep_end - rep_start) far exceeds actual driven duration_s,
    # anchor window to rep_end - duration_s so one report cannot shadow earlier routes of the day.
    rep_dur = max(60.0, float(rep.get("duration_s") or 0.0))
    rep_true_start = max(0.0, rep_end - rep_dur) if (rep_end - rep_start) > (rep_dur * 1.5 + 300.0) else rep_start

    overlap = min(seg_end_f + 120.0, rep_end + 120.0) - max(seg_true_start - 120.0, rep_true_start - 120.0)
    rep_mid = 0.5 * (rep_true_start + rep_end)
    end_dist = abs(rep_end - seg_end_f)
    mid_dist = abs(rep_mid - seg_mid)

    if overlap > 0.0:
      # Prefer reports ending close to the route end (smallest end_dist), then largest overlap
      near_end_bucket = 1 if end_dist <= 300.0 else 0
      key = (near_end_bucket, -end_dist if near_end_bucket else overlap, overlap)
      if best_overlap_key is None or key > best_overlap_key:
        best_overlap_key = key
        best_overlap_report = rep
    elif min(end_dist, mid_dist) <= 600.0 and end_dist < best_nearby_dist:
      best_nearby_dist = end_dist
      best_nearby_report = rep

  chosen = best_overlap_report or best_nearby_report
  return _compact_drive_report(chosen) if chosen is not None else None


def _load_model_health_summary(store: ModelHealthStore | None = None) -> dict[str, Any] | None:
  try:
    health_store = store or ModelHealthStore()
    health = health_store.load_health()
  except Exception:
    return None
  if not isinstance(health, dict):
    return None
  frames_total = int(health.get("frames_total") or 0)
  status = str(health.get("status") or "WAIT")
  if frames_total <= 0 and status == "WAIT":
    return None
  rt = health.get("runtime") if isinstance(health.get("runtime"), dict) else {}
  return {
    "status": status,
    "status_label": str(health.get("status_label") or ""),
    "model_label": str(rt.get("model_name") or ""),
    "longitudinal_mode_label": str(rt.get("longitudinal_mode_label") or ""),
    "inference_avg_ms": float(health.get("exec_ms_mean") or 0.0),
    "inference_p95_ms": float(health.get("exec_ms_p95") or 0.0),
    "overruns_50ms": int(health.get("over_50ms_count") or 0),
    "nonfinite_count": int(health.get("non_finite_count") or 0),
  }


def _status_from_score(score: int) -> str:
  if score >= 85:
    return "good"
  if score >= 70:
    return "fair"
  return "needs_tuning"


def _compute_comprehensive_analysis(
  all_frames: list[dict[str, Any]],
  matched_report: dict[str, Any] | None,
  current_params: dict[str, Any],
  model_health: dict[str, Any] | None,
  *,
  is_full_route: bool,
  sampled_segment_count: int,
  total_segment_count: int,
  episodes: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
  """Computes Drive-Report-compatible quality scores plus longitudinal and lateral control diagnostics."""
  n_frames = len(all_frames)
  episodes = episodes or []

  # 1. DriveReportTracker-compatible quality aggregation over sampled frames
  duration_s = 0.0
  moving_s = 0.0
  idle_s = 0.0
  distance_m = 0.0
  moving_speed_sum = 0.0
  all_speed_sum = 0.0
  max_speed_kph = 0.0

  ratio_auto_s = 0.0
  ratio_steer_s = 0.0
  ratio_pedal_s = 0.0

  a_filt: float | None = None
  jerk_prev_a: float | None = None
  jerk_dt_accum = 0.0
  jerk_sq_sum = 0.0
  jerk_weight_s = 0.0

  lat_sq_sum = 0.0
  lat_weight_s = 0.0
  lat_accel_peak = 0.0

  hb_active = False
  hb_duration = 0.0
  hb_start_speed_kph = 0.0
  hb_peak_decel = 0.0
  hb_manual_votes = 0
  hb_auto_votes = 0
  hb_cooldown_until = -1e9
  auto_hb_count = 0
  manual_hb_count = 0
  auto_peak_decel = 0.0
  manual_peak_decel = 0.0

  def _close_hb(mono_t: float) -> None:
    nonlocal hb_active, hb_duration, hb_manual_votes, hb_auto_votes, hb_cooldown_until
    nonlocal auto_hb_count, manual_hb_count, auto_peak_decel, manual_peak_decel
    if not hb_active:
      return
    dur = hb_duration
    peak = hb_peak_decel
    start_kph = hb_start_speed_kph
    is_manual = hb_manual_votes > 0
    hb_active = False
    hb_duration = 0.0
    hb_manual_votes = 0
    hb_auto_votes = 0
    if dur < HARD_BRAKE_MIN_DURATION_S or peak > HARD_BRAKE_THRESHOLD:
      return
    if start_kph < HARD_BRAKE_MIN_ONSET_SPEED_MPS * 3.6:
      return
    hb_cooldown_until = mono_t + HARD_BRAKE_COOLDOWN_S
    if is_manual:
      manual_hb_count += 1
      manual_peak_decel = min(manual_peak_decel, peak)
    else:
      auto_hb_count += 1
      auto_peak_decel = min(auto_peak_decel, peak)

  # Domain-specific collectors
  accels_moving: list[float] = []
  targets_moving: list[float] = []
  accel_track_sq: list[float] = []
  decel_track_sq: list[float] = []

  open_road_surge_count = 0
  catchup_surge_count = 0
  harsh_decel_count = 0
  departure_count = 0
  gas_override_count = 0
  brake_override_count = 0
  curve_speed_mismatch_count = 0

  low_speed_d_rel: list[float] = []
  low_speed_des_dist: list[float] = []
  low_speed_t_gap: list[float] = []
  low_speed_wide_gap_hits = 0

  steer_types: dict[str, int] = {}
  steer_err_all: list[float] = []
  steer_err_curve: list[float] = []
  lat_active_frames = 0
  lat_sat_frames = 0
  curve_lat_frames = 0
  curve_sat_frames = 0
  lane_offsets: list[float] = []
  lane_offsets_abs: list[float] = []
  steer_override_count = 0
  curve_steer_override_count = 0
  steer_error_ep_count = sum(1 for ep in episodes if ep.get("type") == "steering_tracking_error")

  # Default inter-frame interval when frames are sparse or single
  default_dt = 1.0 / DOWN_SAMPLE_HZ

  for idx, f in enumerate(all_frames):
    v_kph = max(0.0, float(f.get("vEgo", 0.0) or 0.0))
    v_mps = v_kph / 3.6
    a_ego = float(f.get("aEgo", 0.0) or 0.0)
    a_target = float(f.get("aTarget", 0.0) or 0.0)
    gas = bool(f.get("gas", False))
    brake = bool(f.get("brake", False))
    steer = bool(f.get("steer", False))
    pedal = gas or brake
    standstill = bool(f.get("standstill", v_mps < MOVING_SPEED_MPS))
    t_now = float(f.get("t", idx * default_dt) or 0.0)

    has_enabled_field = "enabled" in f or "latActive" in f or "longActive" in f
    lat_active = bool(f.get("latActive", False))
    long_active = bool(f.get("longActive", False))
    op_engaged = bool(f.get("enabled", False) or lat_active or long_active) if has_enabled_field else (not pedal)

    # Discontinuity detection across sampled segments
    if idx == 0:
      dt = default_dt
    else:
      t_prev = float(all_frames[idx - 1].get("t", 0.0) or 0.0)
      raw_dt = t_now - t_prev
      if raw_dt <= 0.0 or raw_dt > 5.0:
        _close_hb(t_prev)
        a_filt = None
        jerk_prev_a = None
        jerk_dt_accum = 0.0
        dt = default_dt
      else:
        dt = min(raw_dt, 1.0)

    f_prev = all_frames[idx - 1] if idx > 0 else None
    if f_prev is not None:
      if gas and not bool(f_prev.get("gas", False)):
        gas_override_count += 1
      if brake and not bool(f_prev.get("brake", False)) and v_kph >= 5.0:
        brake_override_count += 1
      if steer and not bool(f_prev.get("steer", False)) and v_kph >= 20.0:
        steer_override_count += 1
        if max(abs(float(f.get("steerAngle", 0.0) or 0.0)), abs(float(f.get("desiredSteerAngle", 0.0) or 0.0))) >= 15.0:
          curve_steer_override_count += 1
      if bool(f_prev.get("standstill", False)) and not standstill and bool(f.get("hasLead", False)):
        departure_count += 1

    duration_s += dt
    distance_m += v_mps * dt
    all_speed_sum += v_mps * dt
    is_moving = v_mps >= MOVING_SPEED_MPS
    if is_moving:
      moving_s += dt
      moving_speed_sum += v_mps * dt
      if v_kph > max_speed_kph:
        max_speed_kph = v_kph

      if pedal:
        ratio_pedal_s += dt
      elif steer:
        ratio_steer_s += dt
      elif op_engaged:
        ratio_auto_s += dt

      accels_moving.append(a_ego)
      targets_moving.append(a_target)
      if not pedal and (long_active or not has_enabled_field):
        if a_target >= 0.25:
          accel_track_sq.append((a_ego - a_target) ** 2)
        elif a_target <= -0.25:
          decel_track_sq.append((a_ego - a_target) ** 2)

      # Smoothness: exact low-pass filter & >=0.15s jerk window from drive_report.py
      if a_filt is None:
        a_filt = a_ego
      else:
        alpha = dt / (0.20 + dt)
        a_filt += alpha * (a_ego - a_filt)

      if jerk_prev_a is None:
        jerk_prev_a = a_filt
        jerk_dt_accum = 0.0
      else:
        jerk_dt_accum += dt
        if jerk_dt_accum >= 0.15:
          jerk = _clamp((a_filt - jerk_prev_a) / jerk_dt_accum, -15.0, 15.0)
          jerk_sq_sum += (jerk * jerk) * jerk_dt_accum
          jerk_weight_s += jerk_dt_accum
          jerk_prev_a = a_filt
          jerk_dt_accum = 0.0

      curv = float(f.get("curvature", 0.0) or 0.0)
      if abs(curv) < 1e-6 and abs(float(f.get("desiredCurvature", 0.0) or 0.0)) > 1e-6:
        curv = float(f.get("desiredCurvature", 0.0) or 0.0)
      lat_accel = abs(curv) * (v_mps * v_mps)
      if math.isfinite(lat_accel) and lat_accel <= 15.0:
        lat_sq_sum += (lat_accel * lat_accel) * dt
        lat_weight_s += dt
        if lat_accel > lat_accel_peak:
          lat_accel_peak = lat_accel
    else:
      idle_s += dt
      a_filt = a_ego if a_filt is None else a_filt + (dt / (0.20 + dt)) * (a_ego - a_filt)
      jerk_prev_a = None
      jerk_dt_accum = 0.0

    # Hard-brake detection matching drive_report.py
    if a_ego <= HARD_BRAKE_THRESHOLD and t_now >= hb_cooldown_until:
      if not hb_active:
        if v_mps >= HARD_BRAKE_MIN_ONSET_SPEED_MPS:
          hb_active = True
          hb_duration = dt
          hb_start_speed_kph = v_kph
          hb_peak_decel = a_ego
          hb_manual_votes = 1 if brake else 0
          hb_auto_votes = 0 if brake else 1
      else:
        hb_duration += dt
        hb_peak_decel = min(hb_peak_decel, a_ego)
        if brake:
          hb_manual_votes += 1
        else:
          hb_auto_votes += 1
    elif hb_active:
      _close_hb(t_now)

    if a_ego < 0.0 and is_moving:
      if brake:
        manual_peak_decel = min(manual_peak_decel, a_ego)
      elif op_engaged:
        auto_peak_decel = min(auto_peak_decel, a_ego)

    # Surge & deceleration telemetry events
    has_lead = bool(f.get("hasLead", False))
    d_rel = float(f.get("dRel", 0.0) or 0.0)
    if not gas and not brake:
      if (not has_lead or d_rel > 28.0) and v_kph >= 35.0 and (a_ego >= 1.2 or a_target >= 1.35):
        open_road_surge_count += 1
      elif has_lead and d_rel <= 28.0 and a_target >= 1.4:
        catchup_surge_count += 1
      if a_target <= -1.8 or a_ego <= -2.0:
        harsh_decel_count += 1

    # Low-speed lead following gap (3..35 km/h with lead)
    if has_lead and 3.0 <= v_kph <= 35.0 and d_rel > 0.0 and not pedal:
      low_speed_d_rel.append(d_rel)
      des_d = float(f.get("desiredDistance", 0.0) or 0.0)
      if des_d > 0.0:
        low_speed_des_dist.append(des_d)
        if d_rel > des_d * 1.35 and (d_rel - des_d) >= 3.0:
          low_speed_wide_gap_hits += 1
      if v_mps >= 1.0:
        low_speed_t_gap.append(d_rel / v_mps)

    # Curve speed mismatch
    steer_angle = float(f.get("steerAngle", 0.0) or 0.0)
    desired_steer = float(f.get("desiredSteerAngle", 0.0) or 0.0)
    steer_mag = max(abs(steer_angle), abs(desired_steer))
    v_turn_mag = abs(float(f.get("vTurnSpeed", 0) or 0))
    des_speed = float(f.get("desiredSpeed", 0.0) or 0.0)
    des_src = str(f.get("desiredSource", "") or "")
    if v_kph >= 30.0 and steer_mag >= 15.0 and 0 < v_turn_mag < (v_kph - 5.0):
      if des_speed >= (v_kph - 1.0) or des_src != "vturn":
        curve_speed_mismatch_count += 1

    # Lateral telemetry metrics
    l_type = str(f.get("latType", "") or "")
    if l_type:
      steer_types[l_type] = steer_types.get(l_type, 0) + 1

    if v_kph >= 20.0 and not steer:
      steer_err = abs(desired_steer - steer_angle)
      is_curve = steer_mag >= 12.0 or abs(float(f.get("curvature", 0.0) or 0.0)) * (v_mps * v_mps) >= 0.4
      if lat_active or not has_enabled_field:
        lat_active_frames += 1
        steer_err_all.append(steer_err)
        if bool(f.get("latSaturated", False)):
          lat_sat_frames += 1
        if v_kph >= 30.0 and is_curve:
          curve_lat_frames += 1
          steer_err_curve.append(steer_err)
          if bool(f.get("latSaturated", False)):
            curve_sat_frames += 1
      lane_off = f.get("laneOffset")
      if isinstance(lane_off, (int, float)) and math.isfinite(float(lane_off)):
        lane_offsets.append(float(lane_off))
        lane_offsets_abs.append(abs(float(lane_off)))

  if n_frames > 0:
    _close_hb(float(all_frames[-1].get("t", 0.0) or 0.0))

  auto_pct, steer_pct, pedal_pct = _allocate_percentages([ratio_auto_s, ratio_steer_s, ratio_pedal_s])
  if moving_s > 1e-3:
    avg_speed_kph = (moving_speed_sum / moving_s) * 3.6
  elif duration_s > 1e-3:
    avg_speed_kph = (all_speed_sum / duration_s) * 3.6
  else:
    avg_speed_kph = 0.0

  long_jerk_rms = math.sqrt(jerk_sq_sum / jerk_weight_s) if jerk_weight_s > 1e-3 else 0.0
  lat_accel_rms = math.sqrt(lat_sq_sum / lat_weight_s) if lat_weight_s > 1e-3 else 0.0

  long_score_calc = int(round(_clamp(100.0 - max(0.0, long_jerk_rms - 0.15) * 20.0, 35.0, 100.0)))
  lat_score_calc = int(round(_clamp(100.0 - max(0.0, lat_accel_peak - 0.8) * 10.0 - max(0.0, lat_accel_rms - 0.4) * 12.0, 30.0, 100.0)))

  deductions: list[dict[str, Any]] = []
  penalty = 0.0
  if auto_hb_count > 0:
    pts = min(24, auto_hb_count * 6)
    penalty += pts
    deductions.append({"reason": f"자동주행 급정거 {auto_hb_count}회", "points": -pts})
  if manual_hb_count > 0:
    pts = min(32, manual_hb_count * 8)
    penalty += pts
    deductions.append({"reason": f"수동 급정거 {manual_hb_count}회", "points": -pts})
  long_pen = min(15, int(round(max(0.0, (100 - long_score_calc) * 0.4))))
  if long_pen > 0:
    penalty += long_pen
    deductions.append({"reason": "종방향 가감속 변화", "points": -long_pen})
  lat_pen = min(10, int(round(max(0.0, (100 - lat_score_calc) * 0.3))))
  if lat_pen > 0:
    penalty += lat_pen
    deductions.append({"reason": "횡방향 쏠림 가속도", "points": -lat_pen})
  if duration_s >= 60.0 and (auto_pct + steer_pct + pedal_pct) > 0 and auto_pct < 50:
    manual_pen = min(5, int(round((50 - auto_pct) * 0.1)))
    if manual_pen > 0:
      penalty += manual_pen
      deductions.append({"reason": "자동주행 비율 50% 미만", "points": -manual_pen})

  score_calc = int(_clamp(round(100.0 - penalty), 0.0, 100.0))
  grade_calc = _grade_from_score(score_calc)

  computed_quality = {
    "distance_km": round(distance_m / 1000.0, 2),
    "duration_s": round(duration_s, 1),
    "duration_text": format_duration_ko(duration_s),
    "moving_s": round(moving_s, 1),
    "score": score_calc,
    "grade": grade_calc,
    "deductions": deductions,
    "ratios": {"auto_pct": auto_pct, "steer_pct": steer_pct, "pedal_pct": pedal_pct},
    "speed": {
      "avg_kph": round(avg_speed_kph, 1),
      "max_kph": round(max_speed_kph, 1),
      "long_jerk_rms": round(long_jerk_rms, 2),
      "long_score": long_score_calc,
      "lat_accel_peak": round(lat_accel_peak, 2),
      "lat_accel_rms": round(lat_accel_rms, 2),
      "lat_score": lat_score_calc,
    },
    "hard_brakes": {
      "threshold": HARD_BRAKE_THRESHOLD,
      "total_count": auto_hb_count + manual_hb_count,
      "auto_count": auto_hb_count,
      "manual_count": manual_hb_count,
      "auto_peak_decel": round(auto_peak_decel, 2),
      "manual_peak_decel": round(manual_peak_decel, 2),
    },
  }

  use_matched_ref = bool(matched_report is not None and (is_full_route or n_frames == 0))
  if use_matched_ref and matched_report is not None:
    quality_source = "matched_drive_report"
    reference_quality = dict(matched_report)
  elif matched_report is not None:
    quality_source = "segment_computed_with_report_ref"
    reference_quality = dict(computed_quality)
  else:
    quality_source = "segment_computed"
    reference_quality = dict(computed_quality)

  ref_speed = reference_quality.get("speed") if isinstance(reference_quality.get("speed"), dict) else {}
  ref_hb = reference_quality.get("hard_brakes") if isinstance(reference_quality.get("hard_brakes"), dict) else {}
  ref_long_score = int(ref_speed.get("long_score", long_score_calc) or long_score_calc)
  ref_lat_score = int(ref_speed.get("lat_score", lat_score_calc) or lat_score_calc)
  ref_jerk_rms = float(ref_speed.get("long_jerk_rms", round(long_jerk_rms, 2)) or 0.0)
  ref_lat_rms = float(ref_speed.get("lat_accel_rms", round(lat_accel_rms, 2)) or 0.0)
  ref_lat_peak = float(ref_speed.get("lat_accel_peak", round(lat_accel_peak, 2)) or 0.0)
  ref_auto_hb = int(ref_hb.get("auto_count", auto_hb_count) or 0)
  ref_manual_hb = int(ref_hb.get("manual_count", manual_hb_count) or 0)

  drive_report_quality = {
    "source": quality_source,
    "sampledSegments": sampled_segment_count,
    "totalSegments": total_segment_count,
    "isFullRoute": bool(is_full_route),
    "reference": reference_quality,
    "computed": computed_quality,
    "matchedReport": matched_report,
    "modelHealth": model_health,
    "controlPrecision": (
      matched_report.get("control_precision")
      if isinstance(matched_report, dict) and isinstance(matched_report.get("control_precision"), dict)
      else None
    ),
  }

  # Longitudinal findings & structured diagnostics
  ctrl_mode = "op1_hybrid" if str(current_params.get("LongitudinalControlMode", "0")).strip() == "1" else "carrot"
  ctrl_mode_label = "OP 1.0 순정(하이브리드)" if ctrl_mode == "op1_hybrid" else "CarrotPilot"

  accel_track_err_rms = math.sqrt(sum(accel_track_sq) / len(accel_track_sq)) if accel_track_sq else 0.0
  decel_track_err_rms = math.sqrt(sum(decel_track_sq) / len(decel_track_sq)) if decel_track_sq else 0.0
  a_ego_p95 = _percentile(accels_moving, 0.95)
  a_ego_p05 = _percentile(accels_moving, 0.05)
  wide_gap_ratio_pct = (low_speed_wide_gap_hits / len(low_speed_des_dist) * 100.0) if low_speed_des_dist else 0.0

  long_findings: list[str] = []
  if open_road_surge_count >= 2 or a_ego_p95 >= 1.35:
    long_findings.append("open_road_surge")
  if catchup_surge_count >= 1 or (targets_moving and max(targets_moving) > 1.6):
    long_findings.append("catchup_accel_spike")
  if harsh_decel_count >= 1 or ref_auto_hb > 0 or (accels_moving and min(accels_moving) < -2.2):
    long_findings.append("harsh_decel")
  if wide_gap_ratio_pct >= 25.0 and len(low_speed_des_dist) >= 5:
    long_findings.append("low_speed_wide_gap")
  if gas_override_count >= 2:
    long_findings.append("driver_gas_override")
  if brake_override_count >= 2:
    long_findings.append("driver_brake_override")
  if curve_speed_mismatch_count >= 2:
    long_findings.append("curve_speed_mismatch")
  if ref_jerk_rms >= 0.9:
    long_findings.append("high_long_jerk")

  longitudinal_analysis = {
    "controlMode": ctrl_mode,
    "controlModeLabel": ctrl_mode_label,
    "score": ref_long_score,
    "status": _status_from_score(ref_long_score),
    "jerkRms": round(ref_jerk_rms, 2),
    "aEgoP95": round(a_ego_p95, 2),
    "aEgoP05": round(a_ego_p05, 2),
    "maxAccel": round(max(accels_moving), 2) if accels_moving else 0.0,
    "minAccel": round(min(accels_moving), 2) if accels_moving else 0.0,
    "maxTargetAccel": round(max(targets_moving), 2) if targets_moving else 0.0,
    "minTargetAccel": round(min(targets_moving), 2) if targets_moving else 0.0,
    "accelTrackErrRms": round(accel_track_err_rms, 2),
    "decelTrackErrRms": round(decel_track_err_rms, 2),
    "surgeCount": open_road_surge_count + catchup_surge_count,
    "openRoadSurgeCount": open_road_surge_count,
    "catchupSurgeCount": catchup_surge_count,
    "harshDecelCount": harsh_decel_count,
    "hardBrakeAutoCount": ref_auto_hb,
    "hardBrakeManualCount": ref_manual_hb,
    "lowSpeedFollow": {
      "sampleCount": len(low_speed_d_rel),
      "avgDRelM": round(sum(low_speed_d_rel) / len(low_speed_d_rel), 1) if low_speed_d_rel else 0.0,
      "avgDesiredDistM": round(sum(low_speed_des_dist) / len(low_speed_des_dist), 1) if low_speed_des_dist else 0.0,
      "avgTGapSec": round(sum(low_speed_t_gap) / len(low_speed_t_gap), 2) if low_speed_t_gap else 0.0,
      "wideGapRatioPct": round(wide_gap_ratio_pct, 1),
    },
    "departureCount": departure_count,
    "gasOverrideCount": gas_override_count,
    "brakeOverrideCount": brake_override_count,
    "curveSpeedMismatchCount": curve_speed_mismatch_count,
    "findings": long_findings,
  }

  # Lateral findings & structured diagnostics
  dominant_lat_type = max(steer_types.items(), key=lambda kv: kv[1])[0] if steer_types else "unknown"
  steer_err_rms = math.sqrt(sum(e * e for e in steer_err_all) / len(steer_err_all)) if steer_err_all else 0.0
  steer_err_p95 = _percentile(steer_err_all, 0.95)
  curve_steer_err_p95 = _percentile(steer_err_curve, 0.95)
  sat_rate_pct = (lat_sat_frames / lat_active_frames * 100.0) if lat_active_frames else 0.0
  curve_sat_rate_pct = (curve_sat_frames / curve_lat_frames * 100.0) if curve_lat_frames else 0.0
  lane_offset_mean = (sum(lane_offsets) / len(lane_offsets)) if lane_offsets else 0.0
  lane_offset_abs_p95 = _percentile(lane_offsets_abs, 0.95)

  lat_findings: list[str] = []
  if curve_steer_err_p95 >= 2.5 or steer_err_p95 >= 2.8:
    lat_findings.append("high_steer_tracking_error")
  if curve_sat_rate_pct >= 12.0 or sat_rate_pct >= 8.0:
    lat_findings.append("curve_steer_saturation")
  if len(lane_offsets) >= 10 and (abs(lane_offset_mean) >= 0.16 or lane_offset_abs_p95 >= 0.35):
    lat_findings.append("lane_center_bias")
  if ref_lat_peak >= 2.0:
    lat_findings.append("high_lat_accel_peak")
  if steer_override_count >= 2:
    lat_findings.append("driver_steer_override")

  lateral_analysis = {
    "steerControlType": dominant_lat_type,
    "score": ref_lat_score,
    "status": _status_from_score(ref_lat_score),
    "latAccelRms": round(ref_lat_rms, 2),
    "latAccelPeak": round(ref_lat_peak, 2),
    "steerErrRmsDeg": round(steer_err_rms, 2),
    "steerErrP95Deg": round(steer_err_p95, 2),
    "curveSteerErrP95Deg": round(curve_steer_err_p95, 2),
    "saturationRatePct": round(sat_rate_pct, 1),
    "curveSaturationRatePct": round(curve_sat_rate_pct, 1),
    "laneCenterOffsetMeanM": round(lane_offset_mean, 3),
    "laneCenterOffsetAbsP95M": round(lane_offset_abs_p95, 3),
    "steerErrorEpisodeCount": steer_error_ep_count,
    "steerOverrideCount": steer_override_count,
    "curveSteerOverrideCount": curve_steer_override_count,
    "findings": lat_findings,
  }

  return drive_report_quality, longitudinal_analysis, lateral_analysis



async def api_autotune_extract_telemetry(request: web.Request) -> web.Response:
  """Extracts compact telemetry frames and episodes from selected segments of a route."""
  route_filter = ""
  segments_filter: list[str] = []
  include_driver_override = False

  if request.method == "POST":
    try:
      body = await request.json()
      route_filter = body.get("route", "")
      segments_filter = body.get("segments", [])
      include_driver_override = bool(body.get("includeDriverOverride", body.get("include_driver_override", False)))
    except Exception:
      pass
  else:
    route_filter = request.query.get("route", "")
    seg_param = request.query.get("segments", "")
    if seg_param:
      segments_filter = [s.strip() for s in seg_param.split(",") if s.strip()]
    include_param = request.query.get("includeDriverOverride", request.query.get("include_driver_override", "0"))
    include_driver_override = include_param in ("1", "true", "True")

  if not route_filter:
    return web.json_response({"ok": False, "error": "route parameter is required"}, status=400)

  routes = build_routes()
  target_route = None
  for r in routes:
    r_name = r.get("route", "")
    r_title = r.get("title", "")
    if r_name == route_filter or r_title == route_filter or route_filter.endswith(r_title) or route_filter.endswith(r_name):
      target_route = r
      break

  if not target_route:
    return web.json_response({"ok": False, "error": f"route {route_filter} not found"}, status=404)

  segment_folders = target_route.get("segmentFolders", [])
  if segments_filter:
    selected_folders = [s for s in segment_folders if s in segments_filter or os.path.basename(s) in segments_filter]
  else:
    selected_folders = segment_folders

  if not selected_folders:
    selected_folders = segment_folders

  # Sample at most MAX_SAMPLED_SEGMENTS representative segments evenly for quality coverage while staying fast
  is_full_route = (not segments_filter) or (len(selected_folders) == len(segment_folders))
  if len(selected_folders) > MAX_SAMPLED_SEGMENTS:
    idxs = sorted({
      min(len(selected_folders) - 1, round(i * (len(selected_folders) - 1) / (MAX_SAMPLED_SEGMENTS - 1)))
      for i in range(MAX_SAMPLED_SEGMENTS)
    })
    sampled_folders = [selected_folders[i] for i in idxs]
  else:
    sampled_folders = selected_folders

  # Run extraction + Drive Report matching in worker thread so event loop is never blocked
  all_frames, matched_report, model_health = await asyncio.gather(
    asyncio.to_thread(_extract_all_frames_sync, sampled_folders),
    asyncio.to_thread(_find_matched_drive_report, selected_folders),
    asyncio.to_thread(_load_model_health_summary),
  )

  # Subsample all_frames if too large for LLM context
  total_frames = len(all_frames)
  if total_frames > MAX_TELEMETRY_POINTS:
    step = total_frames // MAX_TELEMETRY_POINTS
    sample_frames = all_frames[::step]
  else:
    sample_frames = all_frames

  episodes = _detect_key_episodes(all_frames, include_driver_override=include_driver_override)

  # Count driver overrides in raw frames
  gas_overrides = sum(1 for i in range(1, len(all_frames)) if all_frames[i]["gas"] and not all_frames[i-1]["gas"])
  brake_overrides = sum(1 for i in range(1, len(all_frames)) if all_frames[i]["brake"] and not all_frames[i-1]["brake"] and all_frames[i]["vEgo"] >= 5.0)
  steer_overrides = sum(1 for i in range(1, len(all_frames)) if all_frames[i]["steer"] and not all_frames[i-1]["steer"] and all_frames[i]["vEgo"] >= 20.0)

  # Fetch current parameters
  current_params: dict[str, Any] = {}
  try:
    _, _, by_name, _ = get_settings_cached()
    param_keys = list(by_name.keys())
  except Exception:
    param_keys = [
      "CruiseMaxVals0", "CruiseMaxVals1", "CruiseMaxVals2", "CruiseMaxVals3",
      "CruiseMaxVals4", "CruiseMaxVals5", "CruiseMaxVals6",
      "DynamicTFollow", "DynamicTFollowLC", "EnableSpeedTF", "TFollowGap1",
      "TFollowGap2", "TFollowGap3", "TFollowGap4", "TFollowDecelBoost",
      "AChangeCostStarting", "RadarReactionFactor", "LongitudinalPersonality",
      "LongTuningKpV", "LongTuningKiV", "LongTuningKf", "StoppingAccel",
      "StopDistanceCarrot", "CarSelected3", "LateralTorqueCustom",
      "LateralTorqueKpV", "LateralTorqueKiV", "LateralTorqueKf", "LateralTorqueFriction",
      "LateralTorqueAccelFactor", "SteerRatioRate", "SteerActuatorDelay"
    ]
  current_params = get_param_values(param_keys, {})

  # Compute overall stats
  speeds = [f["vEgo"] for f in all_frames]
  accels = [f["aEgo"] for f in all_frames]
  targets = [f["aTarget"] for f in all_frames]

  stats = {
    "totalFrames": total_frames,
    "durationSec": round(total_frames / DOWN_SAMPLE_HZ, 1),
    "maxSpeedKph": max(speeds) if speeds else 0.0,
    "maxAccel": max(accels) if accels else 0.0,
    "minAccel": min(accels) if accels else 0.0,
    "maxTargetAccel": max(targets) if targets else 0.0,
    "episodeCount": len(episodes),
    "driverOverrides": {
      "gas": gas_overrides,
      "brake": brake_overrides,
      "steer": steer_overrides,
      "total": gas_overrides + brake_overrides + steer_overrides,
      "included": include_driver_override,
    },
  }

  # Build parameter descriptions for active parameters
  param_descriptions: dict[str, Any] = {}
  try:
    for k in current_params.keys():
      p = by_name.get(k)
      if p:
        param_descriptions[k] = {
          "title": p.get("title") or p.get("etitle") or k,
          "descr": (p.get("descr") or p.get("edescr") or "").strip(),
          "min": p.get("min"),
          "max": p.get("max"),
          "default": p.get("default"),
        }
  except Exception:
    pass

  drive_report_quality, longitudinal_analysis, lateral_analysis = _compute_comprehensive_analysis(
    all_frames,
    matched_report,
    current_params,
    model_health,
    is_full_route=is_full_route,
    sampled_segment_count=len(sampled_folders),
    total_segment_count=len(selected_folders),
    episodes=episodes,
  )

  return web.json_response({
    "ok": True,
    "route": route_filter,
    "segmentCount": len(selected_folders),
    "sampledSegmentCount": len(sampled_folders),
    "stats": stats,
    "episodes": episodes,
    "telemetrySample": sample_frames,
    "currentParams": current_params,
    "paramDescriptions": param_descriptions,
    "sourceCodeReference": CORE_CONTROL_SOURCE_CODE,
    "driveReportQuality": drive_report_quality,
    "longitudinalAnalysis": longitudinal_analysis,
    "lateralAnalysis": lateral_analysis,
  })


async def api_autotune_apply_params(request: web.Request) -> web.Response:
  """Applies a batch of recommended parameters with rollback backup creation."""
  try:
    body = await request.json()
  except Exception:
    return web.json_response({"ok": False, "error": "invalid json"}, status=400)

  params_to_set = body.get("params")
  if not isinstance(params_to_set, dict) or not params_to_set:
    return web.json_response({"ok": False, "error": "missing params dict"}, status=400)

  applied: dict[str, Any] = {}
  errors: dict[str, str] = {}
  previous_snapshot: dict[str, Any] = {}

  try:
    _, _, by_name, _ = get_settings_cached()
  except Exception:
    by_name = {}

  # Read previous values for rollback snapshot
  previous_snapshot = get_param_values(list(params_to_set.keys()), {})

  # Apply new values
  for k, raw_v in params_to_set.items():
    try:
      p = by_name.get(k)
      val: Any = str(raw_v)
      if p is not None:
        try:
          if isinstance(p.get("min"), (int, float)) and isinstance(p.get("max"), (int, float)):
            fv = float(val)
            fv = clamp_numeric(fv, p)
            if isinstance(p.get("min"), int) and isinstance(p.get("max"), int) and isinstance(p.get("default"), int):
              val = int(round(fv))
            else:
              val = fv
        except Exception:
          pass

      set_param_value(k, val, p)
      applied[k] = val

      # Record param change in history
      prev_v = previous_snapshot.get(k)
      if str(prev_v) != str(val):
        try:
          append_param_change(
            k,
            prev_v,
            val,
            source="autotuner",
            engaged=False,
          )
        except Exception:
          pass
    except Exception as exc:
      errors[k] = str(exc)

  return web.json_response({
    "ok": len(errors) == 0,
    "applied": applied,
    "errors": errors,
    "error": "; ".join(f"{k}: {err}" for k, err in errors.items()) if errors else "",
    "rollbackSnapshot": previous_snapshot,
  })


async def api_autotune_get_config(request: web.Request) -> web.Response:
  """Retrieves persisted AI configuration from device params with file fallback."""
  cfg = {}
  try:
    if HAS_PARAMS:
      params = Params()
      val = params.get(AI_CONFIG_PARAM_KEY)
      if val:
        if isinstance(val, (bytes, bytearray)):
          val = val.decode("utf-8")
        cfg = json.loads(val)
  except Exception:
    pass

  if not cfg:
    try:
      file_path = f"/data/params/d/{AI_CONFIG_PARAM_KEY}"
      if os.path.isfile(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
          cfg = json.loads(f.read().strip())
    except Exception:
      pass

  return web.json_response({"ok": True, "config": cfg})


async def api_autotune_set_config(request: web.Request) -> web.Response:
  """Persists AI configuration to device params and filesystem so it survives reboots and syncs across all devices."""
  try:
    body = await request.json()
    cfg = body.get("config", {})
    if isinstance(cfg, dict):
      serialized = json.dumps(cfg)
      if HAS_PARAMS:
        try:
          params = Params()
          params.put(AI_CONFIG_PARAM_KEY, serialized)
        except Exception:
          pass
      try:
        os.makedirs("/data/params/d", exist_ok=True)
        with open(f"/data/params/d/{AI_CONFIG_PARAM_KEY}", "w", encoding="utf-8") as f:
          f.write(serialized)
      except Exception:
        pass
    return web.json_response({"ok": True, "config": cfg})
  except Exception as exc:
    return web.json_response({"ok": False, "error": str(exc)}, status=400)


def register(app: web.Application) -> None:
  app.router.add_post("/api/autotune/extract-telemetry", api_autotune_extract_telemetry)
  app.router.add_get("/api/autotune/extract-telemetry", api_autotune_extract_telemetry)
  app.router.add_post("/api/autotune/apply-params", api_autotune_apply_params)
  app.router.add_get("/api/autotune/config", api_autotune_get_config)
  app.router.add_post("/api/autotune/config", api_autotune_set_config)
