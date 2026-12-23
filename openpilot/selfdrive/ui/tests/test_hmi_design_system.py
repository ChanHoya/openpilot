"""Tests verifying CarrotPilot HMI & Warm Graphite & Ember design system integration."""

from __future__ import annotations

from dataclasses import dataclass

from openpilot.selfdrive.ui import hmi_tokens as HMI
from openpilot.selfdrive.ui.layouts import sidebar
from openpilot.selfdrive.ui.mici.onroad import alert_renderer as mici_alert
from openpilot.selfdrive.ui.onroad import (
  alert_renderer,
  augmented_road_view,
  camera_scc_button,
  drive_report_dialog,
)
from openpilot.selfdrive.ui.ui_state import UIStatus


def _rgba(color) -> tuple[int, int, int, int]:
  return (color.r, color.g, color.b, color.a)


def test_hmi_tokens_match_design_system_spec():
  assert HMI.CHARCOAL_950 == (8, 7, 7, 255)
  assert HMI.CHARCOAL_900 == (16, 15, 14, 255)
  assert HMI.CHARCOAL_990 == (5, 5, 4, 255)
  assert HMI.IVORY_50 == (247, 245, 242, 255)
  assert HMI.IVORY_200 == (230, 226, 218, 255)
  assert HMI.IVORY_500 == (154, 148, 138, 255)
  assert HMI.EMBER_500 == (240, 130, 62, 255)
  assert HMI.EMBER_450 == (245, 138, 69, 255)
  assert HMI.SAGE_500 == (66, 194, 133, 255)
  assert HMI.AMBER_500 == (245, 200, 76, 255)
  assert HMI.CRIMSON_500 == (240, 56, 78, 255)
  assert HMI.CRIMSON_800 == (163, 33, 30, 255)
  assert HMI.CRIMSON_950 == (34, 6, 6, 255)

  assert HMI.DEVICE_CPU_LIMIT == 80
  assert HMI.DEVICE_MEM_LIMIT == 85
  assert HMI.DEVICE_DISK_FREE_LIMIT == 15
  assert HMI.DEVICE_VOLT_LIMIT == 11.8
  assert HMI.SPEED_LIMIT_OVER_HYSTERESIS == 2
  assert HMI.LEAD_DANGER_DIST == 6.5
  assert HMI.LEAD_CAUTION_DIST == 11.0
  assert HMI.SCRIM_STEPS == 6


def test_to_color_uses_stub_pyray_and_clamps_alpha():
  @dataclass(frozen=True)
  class StubColor:
    r: int
    g: int
    b: int
    a: int

  class StubRl:
    Color = StubColor

  c = HMI.to_color(HMI.EMBER_500, alpha=120, rl_mod=StubRl)
  assert isinstance(c, StubColor)
  assert c == StubColor(240, 130, 62, 120)
  assert HMI.to_color(HMI.IVORY_50, alpha=999, rl_mod=StubRl).a == 255
  assert HMI.to_color(HMI.IVORY_50, alpha=-10, rl_mod=StubRl).a == 0


def test_onroad_and_offroad_components_use_hmi_semantic_colors():
  assert _rgba(augmented_road_view.BORDER_COLORS[UIStatus.ENGAGED]) == HMI.EMBER_500
  assert _rgba(augmented_road_view.BORDER_COLORS[UIStatus.DISENGAGED]) == HMI.BORDER_DISENGAGED
  assert _rgba(augmented_road_view.BORDER_COLORS[UIStatus.OVERRIDE]) == HMI.BORDER_OVERRIDE

  assert _rgba(camera_scc_button.SCC_MODE_COLORS[0]) == HMI.IVORY_500
  assert _rgba(camera_scc_button.SCC_MODE_COLORS[1]) == HMI.EMBER_500
  assert _rgba(camera_scc_button.SCC_MODE_COLORS[2]) == HMI.AMBER_500
  assert _rgba(camera_scc_button.SCC_MODE_COLORS[3]) == HMI.SAGE_500

  assert alert_renderer.ALERT_BORDER_RADIUS == 16
  assert _rgba(alert_renderer.ALERT_BORDER_COLORS[alert_renderer.AlertStatus.userPrompt]) == HMI.AMBER_500
  assert _rgba(alert_renderer.ALERT_BORDER_COLORS[alert_renderer.AlertStatus.critical]) == HMI.CRIMSON_500
  assert _rgba(mici_alert.ALERT_COLORS[mici_alert.AlertStatus.userPrompt]) == HMI.EMBER_500
  assert _rgba(mici_alert.ALERT_COLORS[mici_alert.AlertStatus.critical]) == HMI.CRIMSON_500

  assert _rgba(drive_report_dialog.COLOR_AUTO) == HMI.SAGE_500
  assert _rgba(drive_report_dialog.COLOR_STEER) == HMI.AMBER_500
  assert _rgba(drive_report_dialog.COLOR_PEDAL) == HMI.EMBER_500
  assert _rgba(drive_report_dialog.COLOR_DANGER) == HMI.CRIMSON_500
  assert _rgba(drive_report_dialog.BG_PANEL)[:3] == HMI.CHARCOAL_900[:3]
  assert _rgba(drive_report_dialog.BORDER_ACTIVE) == HMI.EMBER_500

  assert _rgba(sidebar.Colors.GOOD) == HMI.IVORY_50
  assert _rgba(sidebar.Colors.WARNING) == HMI.AMBER_500
  assert _rgba(sidebar.Colors.DANGER) == HMI.CRIMSON_500
