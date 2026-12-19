import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

if "capnp" not in sys.modules:
  sys.modules["capnp"] = MagicMock()
if "serial" not in sys.modules:
  sys.modules["serial"] = MagicMock()

import pytest
import openpilot.selfdrive.carrot.server.features.autotune as autotune


def test_detect_key_episodes():
  # Create synthetic frames with a departure event, harsh acceleration, and harsh decel
  frames = [
    # 1. Standstill
    {
      "t": 0.0, "vEgo": 0.0, "aEgo": 0.0, "aTarget": 0.0, "aCmd": 0.0,
      "gas": False, "brake": False, "steer": False, "standstill": True,
      "hasLead": True, "dRel": 3.0, "vLead": 0.0, "aLead": 0.0, "jLead": 0.0,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    # 2. Departure start
    {
      "t": 0.5, "vEgo": 2.5, "aEgo": 0.8, "aTarget": 1.2, "aCmd": 1.4,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 4.5, "vLead": 8.0, "aLead": 1.5, "jLead": 0.5,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    # 3. Harsh catch-up acceleration spike (aTarget > 1.4)
    {
      "t": 1.5, "vEgo": 12.0, "aEgo": 1.6, "aTarget": 1.95, "aCmd": 2.1,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 10.0, "vLead": 22.0, "aLead": 1.8, "jLead": 1.0,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    # 4. Harsh braking (aTarget < -1.8 without driver brake pedal)
    {
      "t": 5.0, "vEgo": 35.0, "aEgo": -0.2, "aTarget": 0.0, "aCmd": 0.0,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 15.0, "vLead": 35.0, "aLead": 0.0, "jLead": 0.0,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    {
      "t": 5.5, "vEgo": 30.0, "aEgo": -1.5, "aTarget": -2.1, "aCmd": -2.2,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 11.0, "vLead": 20.0, "aLead": -2.0, "jLead": -0.5,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    # 5. Steering error (> 3.0 deg at > 30 km/h)
    {
      "t": 10.0, "vEgo": 60.0, "aEgo": 0.0, "aTarget": 0.0, "aCmd": 0.0,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": False, "dRel": 0.0, "vLead": 0.0, "aLead": 0.0, "jLead": 0.0,
      "steerAngle": 2.0, "desiredSteerAngle": 6.5, "steerTorque": 0.8
    },
    # 6. Driver overrides
    {
      "t": 15.0, "vEgo": 45.0, "aEgo": -0.5, "aTarget": 1.2, "aCmd": 1.2,
      "gas": False, "brake": True, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 8.0, "vLead": 30.0, "aLead": -1.0, "jLead": 0.0,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    {
      "t": 20.0, "vEgo": 10.0, "aEgo": 0.2, "aTarget": 0.4, "aCmd": 0.4,
      "gas": True, "brake": False, "steer": False, "standstill": False,
      "hasLead": True, "dRel": 18.0, "vLead": 25.0, "aLead": 1.0, "jLead": 0.0,
      "steerAngle": 0.0, "desiredSteerAngle": 0.0, "steerTorque": 0.0
    },
    {
      "t": 25.0, "vEgo": 55.0, "aEgo": 0.0, "aTarget": 0.0, "aCmd": 0.0,
      "gas": False, "brake": False, "steer": True, "standstill": False,
      "hasLead": False, "dRel": 0.0, "vLead": 0.0, "aLead": 0.0, "jLead": 0.0,
      "steerAngle": 5.0, "desiredSteerAngle": 1.0, "steerTorque": 0.3
    },
    {
      "t": 30.0, "vEgo": 53.0, "aEgo": 0.0, "aTarget": 0.0, "aCmd": 0.0,
      "gas": False, "brake": False, "steer": False, "standstill": False,
      "hasLead": False, "dRel": 0.0, "vLead": 0.0, "aLead": 0.0, "jLead": 0.0,
      "steerAngle": 42.0, "desiredSteerAngle": 45.0, "steerTorque": 0.6,
      "vTurnSpeed": 44, "desiredSpeed": 65.0, "desiredSource": "model"
    }
  ]

  # Test default (excluded)
  episodes_default = autotune._detect_key_episodes(frames, include_driver_override=False)
  types_default = [e["type"] for e in episodes_default]
  assert "departure_start" in types_default
  assert "harsh_catchup_accel" in types_default
  assert "harsh_decel" in types_default
  assert "steering_tracking_error" in types_default
  assert "curve_speed_mismatch" in types_default
  assert "driver_brake_override" not in types_default
  assert "driver_gas_override" not in types_default
  assert "driver_steer_override" not in types_default

  # Test included
  episodes_included = autotune._detect_key_episodes(frames, include_driver_override=True)
  types_included = [e["type"] for e in episodes_included]
  assert "driver_brake_override" in types_included
  assert "driver_gas_override" in types_included
  assert "driver_steer_override" in types_included


@pytest.mark.asyncio
async def test_apply_params_and_rollback():
  mock_params_store = {
    "CruiseMaxVals1": "200",
    "DynamicTFollow": "30",
  }

  def mock_get_param_values(keys, defaults):
    return {k: mock_params_store.get(k, defaults.get(k, 0)) for k in keys}

  def mock_set_param_value(k, v, p=None):
    mock_params_store[k] = str(v)

  with patch.object(autotune, "HAS_PARAMS", True), \
       patch.object(autotune, "get_param_values", side_effect=mock_get_param_values), \
       patch.object(autotune, "set_param_value", side_effect=mock_set_param_value):

    # Apply new parameters
    req_mock = MagicMock()
    req_mock.json = AsyncMock(return_value={
      "params": {
        "CruiseMaxVals1": "145",
        "DynamicTFollow": "12",
      }
    })

    resp = await autotune.api_autotune_apply_params(req_mock)
    payload = json.loads(resp.text)

    assert payload["ok"] is True
    assert str(payload["applied"]["CruiseMaxVals1"]) == "145"
    assert str(payload["applied"]["DynamicTFollow"]) == "12"
    assert payload["rollbackSnapshot"] == {"CruiseMaxVals1": "200", "DynamicTFollow": "30"}
    assert mock_params_store["CruiseMaxVals1"] == "145"
    assert mock_params_store["DynamicTFollow"] == "12"

    # Rollback to previous snapshot
    req_rollback = MagicMock()
    req_rollback.json = AsyncMock(return_value={
      "params": payload["rollbackSnapshot"]
    })

    resp_rb = await autotune.api_autotune_apply_params(req_rollback)
    payload_rb = json.loads(resp_rb.text)

    assert payload_rb["ok"] is True
    assert mock_params_store["CruiseMaxVals1"] == "200"
    assert mock_params_store["DynamicTFollow"] == "30"


@pytest.mark.asyncio
async def test_extract_telemetry_missing_route():
  req_mock = MagicMock()
  req_mock.json = AsyncMock(return_value={"route": ""})
  req_mock.query.get.return_value = ""

  resp = await autotune.api_autotune_extract_telemetry(req_mock)
  assert resp.status == 400
  payload = json.loads(resp.text)
  assert payload["ok"] is False


@pytest.mark.asyncio
async def test_extract_telemetry_structure_with_code_reference():
  req_mock = MagicMock()
  req_mock.json = AsyncMock(return_value={"route": "test_route", "segments": []})
  req_mock.query.get.return_value = "test_route"

  with patch.object(autotune, "build_routes", return_value=[{"route": "test_route", "title": "test_route", "segmentFolders": ["test_seg"]}]), \
       patch.object(autotune, "_extract_all_frames_sync", return_value=[]), \
       patch.object(autotune, "get_settings_cached", return_value=(None, None, {"TurnSpeedControlMode": {"title": "턴속도제어", "descr": "0:안함 1:비전"}}, None)), \
       patch.object(autotune, "get_param_values", return_value={"TurnSpeedControlMode": "3"}):
    resp = await autotune.api_autotune_extract_telemetry(req_mock)
    assert resp.status == 200
    payload = json.loads(resp.text)
    assert payload["ok"] is True
    assert "sourceCodeReference" in payload
    assert "min(v_cruise_kph, carrot_man.desiredSpeed)" in payload["sourceCodeReference"]
    assert "paramDescriptions" in payload
    assert "TurnSpeedControlMode" in payload["paramDescriptions"]
    assert "driveReportQuality" in payload
    assert "longitudinalAnalysis" in payload
    assert "lateralAnalysis" in payload
    assert payload["sampledSegmentCount"] == 1


def test_find_matched_drive_report_and_comprehensive_analysis(tmp_path):
  from openpilot.selfdrive.carrot.drive_report import DriveReportStore

  store = DriveReportStore(base_dir=tmp_path)
  saved = store.save_report({
    "report_id": "20261218_150241",
    "time_range_label": "2026-12-18 14:40 ~ 15:02",
    "vehicle_name": "GENESIS_G80_2ND_GEN_FL",
    "started_at": 1797601200.0,
    "ended_at": 1797602561.0,
    "distance_km": 12.4,
    "duration_s": 1361.0,
    "duration_text": "22분 41초",
    "score": 84,
    "grade": "A",
    "ratios": {"auto_pct": 88, "steer_pct": 4, "pedal_pct": 8},
    "speed": {"avg_kph": 34.2, "max_kph": 82.0, "long_jerk_rms": 0.65, "long_score": 90, "lat_accel_peak": 1.6, "lat_accel_rms": 0.45, "lat_score": 91},
    "hard_brakes": {"threshold": -2.8, "total_count": 1, "auto_count": 1, "manual_count": 0, "auto_peak_decel": -3.0, "manual_peak_decel": 0.0},
    "deductions": [{"reason": "자동주행 급정거 1회", "points": -6}],
    "control_precision": {
      "has_data": True,
      "longitudinal": {"accel_track_err_rms": 0.48, "decel_track_err_rms": 0.25, "act_track_err_rms": 0.2, "two_stage_stop_count": 1, "departure_delay_avg_s": 0.4, "departure_count": 2},
      "lead_follow": {"follow_time_s": 120.0, "follow_ratio_pct": 50.0, "v_rel_rms": 0.7, "decel_reaction_avg_s": 0.75, "decel_event_count": 3, "accel_reaction_avg_s": 0.45, "accel_event_count": 2},
      "lateral": {"lat_err_rms": 0.19, "curve_lat_err_rms": 0.34, "saturation_pct": 9.2, "oscillation_count": 2, "angle_offset_avg_deg": 0.3, "active_time_s": 200.0},
    },
  })

  with patch.object(autotune, "route_time_bounds", return_value=(1797601210, 1797602550)):
    matched = autotune._find_matched_drive_report(["0000018e--87990d1619--0"], store=store)
    assert matched is not None
    assert matched["report_id"] == saved["report_id"]
    assert matched["score"] == 84

  with patch.object(autotune, "route_time_bounds", return_value=(0, 0)):
    assert autotune._find_matched_drive_report(["synthetic--0"], store=store) is None

  # Synthetic multi-segment frames covering open-road surge, low-speed wide gap, curve tracking error & saturation, lane bias
  frames = []
  t = 0.0
  # Segment A: open-road surge + curve tracking error + saturation + left bias
  for i in range(15):
    frames.append({
      "t": round(t, 2),
      "vEgo": 50.0,
      "aEgo": 1.45 if i < 6 else 0.1,
      "aTarget": 1.50 if i < 6 else 0.1,
      "aCmd": 1.40,
      "gas": False,
      "brake": False,
      "steer": False,
      "standstill": False,
      "enabled": True,
      "latActive": True,
      "longActive": True,
      "hasLead": False,
      "dRel": 0.0,
      "vLead": 0.0,
      "steerAngle": 20.0,
      "desiredSteerAngle": 24.5,
      "steerTorque": 0.9,
      "curvature": 0.006,
      "desiredCurvature": 0.0065,
      "latType": "torque",
      "latSaturated": i < 5,
      "desiredDistance": 0.0,
      "laneOffset": 0.25,
      "vTurnSpeed": 38,
      "desiredSpeed": 60.0,
      "desiredSource": "model",
    })
    t += 0.2

  # Discontinuous jump to Segment B: low-speed follow with wide gap
  t = 120.0
  for i in range(10):
    frames.append({
      "t": round(t, 2),
      "vEgo": 18.0,
      "aEgo": 0.1,
      "aTarget": 0.2,
      "aCmd": 0.2,
      "gas": False,
      "brake": False,
      "steer": False,
      "standstill": False,
      "enabled": True,
      "latActive": True,
      "longActive": True,
      "hasLead": True,
      "dRel": 20.0,
      "vLead": 18.0,
      "steerAngle": 1.0,
      "desiredSteerAngle": 1.2,
      "steerTorque": 0.1,
      "curvature": 0.0005,
      "desiredCurvature": 0.0005,
      "latType": "torque",
      "latSaturated": False,
      "desiredDistance": 10.0,
      "laneOffset": 0.22,
      "vTurnSpeed": 0,
      "desiredSpeed": 60.0,
      "desiredSource": "cruise",
    })
    t += 0.2

  dq, la, lat = autotune._compute_comprehensive_analysis(
    frames,
    matched,
    {"LongitudinalControlMode": "0", "TurnSpeedControlMode": "3"},
    {"status": "PASS", "model_label": "Scarab", "inference_avg_ms": 33.9},
    is_full_route=True,
    sampled_segment_count=2,
    total_segment_count=2,
  )

  assert dq["source"] == "matched_drive_report"
  assert dq["reference"]["score"] == 84
  assert dq["modelHealth"]["model_label"] == "Scarab"
  assert dq["controlPrecision"]["has_data"] is True
  assert dq["controlPrecision"]["longitudinal"]["two_stage_stop_count"] == 1
  assert dq["controlPrecision"]["lateral"]["oscillation_count"] == 2

  assert la["controlMode"] == "carrot"
  assert la["openRoadSurgeCount"] >= 2
  assert "open_road_surge" in la["findings"]
  assert "low_speed_wide_gap" in la["findings"]
  assert "curve_speed_mismatch" in la["findings"]

  assert lat["steerControlType"] == "torque"
  assert lat["curveSteerErrP95Deg"] >= 4.0
  assert lat["curveSaturationRatePct"] > 12.0
  assert "high_steer_tracking_error" in lat["findings"]
  assert "curve_steer_saturation" in lat["findings"]
  assert "lane_center_bias" in lat["findings"]


def test_find_matched_drive_report_handles_pre_ntp_clock_jumps(tmp_path):
  from openpilot.selfdrive.carrot.drive_report import DriveReportStore

  store = DriveReportStore(base_dir=tmp_path)
  # Mimic real comma 3X pre-NTP started_at (~22:32 previous day) while ended_at & duration_s are accurate
  store.save_report({
    "report_id": "20261218_134301",
    "started_at": 1797514340.0,
    "ended_at": 1797568981.0,
    "duration_s": 1045.3,
    "score": 83,
    "grade": "A",
  })
  store.save_report({
    "report_id": "20261218_135304",
    "started_at": 1797514340.0,
    "ended_at": 1797569584.0,
    "duration_s": 415.1,
    "score": 82,
    "grade": "A",
  })
  store.save_report({
    "report_id": "20261218_150339",
    "started_at": 1797514340.0,
    "ended_at": 1797573819.0,
    "duration_s": 1276.3,
    "score": 74,
    "grade": "B",
  })

  # Route 18c (20 segs, pre-NTP start at 1797514299, ends at 1797568979) -> must match 20261218_134301
  with patch.object(autotune, "route_time_bounds", return_value=(1797514299, 1797568979)):
    m1 = autotune._find_matched_drive_report([f"0000018c--ceb98495a1--{i}" for i in range(20)], store=store)
    assert m1 is not None and m1["report_id"] == "20261218_134301"

  # Route 18d (9 segs, ends at 1797569588) -> must match 20261218_135304
  with patch.object(autotune, "route_time_bounds", return_value=(1797514300, 1797569588)):
    m2 = autotune._find_matched_drive_report([f"0000018d--44843aaada--{i}" for i in range(9)], store=store)
    assert m2 is not None and m2["report_id"] == "20261218_135304"

  # Route 18e (22 segs, ends at 1797573815) -> must match 20261218_150339
  with patch.object(autotune, "route_time_bounds", return_value=(1797514299, 1797573815)):
    m3 = autotune._find_matched_drive_report([f"0000018e--87990d1619--{i}" for i in range(22)], store=store)
    assert m3 is not None and m3["report_id"] == "20261218_150339"



