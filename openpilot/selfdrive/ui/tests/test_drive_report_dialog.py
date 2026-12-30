from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pyray as rl
import pytest

from openpilot.selfdrive.carrot.drive_report import DriveReportStore, DriveReportTracker
from openpilot.selfdrive.ui.layouts.home import HomeLayout
from openpilot.selfdrive.ui.onroad import augmented_road_view
from openpilot.selfdrive.ui.onroad.drive_report_dialog import (
  DriveReportDialog,
  DriveReportMiniHud,
  ICON_AUTO,
  ICON_BRAKE,
  ICON_GAS,
  ICON_STEER,
)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import ASSETS_DIR, MousePos, gui_app
from openpilot.system.ui.widgets import Widget


def _sample_report() -> dict:
  return {
    "report_id": "20261123_185012",
    "time_range_label": "2026-11-23 18:12 ~ 18:50",
    "vehicle_name": "GENESIS G80 FL",
    "distance_m": 24600.0,
    "distance_km": 24.6,
    "duration_s": 2294.0,
    "duration_text": "38분 14초",
    "moving_s": 1950.0,
    "moving_text": "32분 30초",
    "idle_s": 344.0,
    "idle_text": "5분 44초",
    "score": 91,
    "grade": "A",
    "deductions": [{"reason": "수동 급정거 1회", "points": -8}],
    "ratios": {"auto_pct": 82, "steer_pct": 5, "pedal_pct": 13},
    "controls": {
      "auto": {"label": "자동주행", "seconds": 1881.0, "count": 6, "text": "31분 21초 (6회)"},
      "steer": {"label": "수동조향", "seconds": 112.0, "count": 4, "text": "1분 52초 (4회)"},
      "gas": {"label": "수동페달 (가속)", "seconds": 184.0, "count": 9, "text": "3분 04초 (9회)"},
      "brake": {"label": "수동페달 (브레이크)", "seconds": 117.0, "count": 7, "text": "1분 57초 (7회)"},
    },
    "speed": {
      "avg_kph": 38.5,
      "max_kph": 84.2,
      "long_jerk_rms": 0.42,
      "long_score": 92,
      "lat_accel_peak": 1.65,
      "lat_score": 91,
    },
    "hard_brakes": {
      "threshold": -2.8,
      "total_count": 1,
      "auto_count": 0,
      "manual_count": 1,
      "auto_peak_decel": 0.0,
      "manual_peak_decel": -3.12,
      "events": [
        {
          "time_str": "18:34",
          "source": "manual",
          "source_label": "수동",
          "start_speed_kph": 54,
          "end_speed_kph": 12,
          "peak_decel": -3.12,
        }
      ],
    },
    "file_path": "/data/drive_reports/20261123_185012.json",
  }


@pytest.fixture
def mock_raylib(monkeypatch):
  drawn_labels = []
  drawn_label_sizes = []
  drawn_icons = []
  drawn_textures = []
  drawn_texts = []
  monkeypatch.setattr(gui_app, "font", lambda weight=None: MagicMock())
  monkeypatch.setattr(gui_app, "texture", lambda asset_path, w=None, h=None, **kwargs: (
    drawn_icons.append(asset_path) or NS(id=1, width=w or 128, height=h or 128, asset_path=asset_path)
  ))
  monkeypatch.setattr("openpilot.system.ui.lib.text_measure.measure_text_cached", lambda font, text, size: rl.Vector2(len(str(text)) * 12, size))
  monkeypatch.setattr("openpilot.selfdrive.ui.layouts.home.measure_text_cached", lambda font, text, size: rl.Vector2(len(str(text)) * 12, size))

  def _cap_label(rect, text, *args, **kwargs):
    drawn_labels.append((rect, str(text)))
    fs = args[0] if len(args) >= 1 else kwargs.get("font_size", 0)
    drawn_label_sizes.append((str(text), int(fs)))

  monkeypatch.setattr("openpilot.selfdrive.ui.onroad.drive_report_dialog.gui_label", _cap_label)
  monkeypatch.setattr("openpilot.selfdrive.ui.layouts.home.gui_label", _cap_label)
  monkeypatch.setattr(rl, "draw_rectangle_rec", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_rectangle_rounded", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_rectangle_rounded_lines_ex", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_line_ex", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_circle", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_ring", lambda *args, **kwargs: None)
  monkeypatch.setattr(rl, "draw_text_ex", lambda font, text, *args, **kwargs: drawn_texts.append(str(text)))

  def _cap_tex(tex, src, dst, origin, rot, tint):
    drawn_textures.append((getattr(tex, "asset_path", ""), tint))

  monkeypatch.setattr(rl, "draw_texture_pro", _cap_tex)
  monkeypatch.setattr(rl, "is_key_pressed", lambda *args, **kwargs: False)
  monkeypatch.setattr(rl, "check_collision_point_rec", lambda pos, rec: (
    rec.x <= pos.x <= rec.x + rec.width and rec.y <= pos.y <= rec.y + rec.height
  ))
  return NS(labels=drawn_labels, label_sizes=drawn_label_sizes, icons=drawn_icons, textures=drawn_textures, texts=drawn_texts)


def test_drive_report_icon_assets_exist():
  for asset_rel in (ICON_AUTO, ICON_STEER, ICON_GAS, ICON_BRAKE):
    path = Path(ASSETS_DIR) / asset_rel
    assert path.is_file(), f"missing asset: {path}"


def test_dialog_renders_all_three_pages_and_handles_touch(mock_raylib):
  closed_calls = []
  report = _sample_report()
  dialog = DriveReportDialog(
    report,
    on_close=lambda: closed_calls.append(True),
  )

  # Render page 0 (2160x1080 widescreen C3/3X)
  mock_raylib.labels.clear()
  mock_raylib.icons.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts_p0 = [t for _, t in mock_raylib.labels]
  assert set(mock_raylib.icons) == {ICON_AUTO, ICON_STEER, ICON_GAS, ICON_BRAKE}
  assert any("자동주행 82%" in t for t in texts_p0)
  assert any("수동조향 5%" in t for t in texts_p0)
  assert any("수동페달 13%" in t for t in texts_p0)
  assert any("정차 5분 44초" in t for t in texts_p0)
  assert any("31분 21초 (6회)" in t for t in texts_p0)

  # Touch next button -> Page 1
  next_btn = dialog._btn_next
  dialog._handle_mouse_release(MousePos(next_btn.x + 10, next_btn.y + 10))
  assert dialog.page == 1
  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts_p1 = [t for _, t in mock_raylib.labels]
  assert any("38.5 km/h" in t for t in texts_p1)
  assert any("84.2 km/h" in t for t in texts_p1)

  # Touch 3rd tab directly -> Page 2
  tab3 = dialog._tab_rects[2]
  dialog._handle_mouse_release(MousePos(tab3.x + 10, tab3.y + 10))
  assert dialog.page == 2
  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts_p2 = [t for _, t in mock_raylib.labels]
  assert any("자동주행 급정거" in t for t in texts_p2)
  assert any("수동 급정거" in t for t in texts_p2)
  assert any("단말에 저장되었습니다" in t for t in texts_p2)
  assert not any("카톡" in t for t in texts_p2)

  # Close button dismisses dialog
  dialog._handle_mouse_release(MousePos(dialog._btn_done.x + 10, dialog._btn_done.y + 10))
  assert dialog.is_closed is True
  assert closed_calls == [True]


def test_dialog_auto_closes_when_shifting_out_of_park(mock_raylib, monkeypatch):
  pushed = []
  popped = []
  nav_stack = [object()]

  def fake_push(w):
    nav_stack.append(w)
    pushed.append(w)

  def fake_pop(idx=None):
    target_idx = len(nav_stack) - 1 if idx is None else idx
    popped.append(nav_stack.pop(target_idx))

  monkeypatch.setattr(gui_app, "_nav_stack", nav_stack, raising=False)
  monkeypatch.setattr(gui_app, "push_widget", fake_push)
  monkeypatch.setattr(gui_app, "pop_widget", fake_pop)
  monkeypatch.setattr(gui_app, "widget_in_stack", lambda w: w in nav_stack)

  car_state = NS(gearShifter="park", vEgo=0.0, aEgo=0.0, steeringPressed=False, gasPressed=False, brakePressed=False)

  class FakeSM(dict):
    def __init__(self):
      super().__init__({
        "carState": car_state,
        "carControl": NS(enabled=False, latActive=False, longActive=False),
        "selfdriveState": NS(enabled=False),
      })
      self.valid = {"carState": True, "carControl": True, "selfdriveState": True, "controlsState": False}
      self.updated = {"carState": True}
      self.recv_frame = {"carState": 1}

  sm = FakeSM()
  monkeypatch.setattr(ui_state, "started", True)
  monkeypatch.setattr(ui_state, "sm", sm)

  dialog = DriveReportDialog(_sample_report())
  gui_app.push_widget(dialog)
  assert len(nav_stack) == 2

  dialog._update_state()
  assert not dialog.is_closed

  sm["carState"].gearShifter = "drive"
  dialog._update_state()
  assert dialog.is_closed is True
  assert popped == [dialog]


def test_augmented_road_view_hook_triggers_popup_on_park_and_skips_short_trip(tmp_path, mock_raylib, monkeypatch):
  pushed = []
  monkeypatch.setattr(gui_app, "push_widget", lambda w: pushed.append(w))

  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._drive_report_tracker = DriveReportTracker(min_distance_m=300.0, min_duration_s=60.0)
  view._drive_report_store = DriveReportStore(base_dir=tmp_path)
  view._drive_report_dialog = None
  view._last_drive_report_car_frame = -1

  class FakeSM(dict):
    def __init__(self):
      super().__init__({
        "carState": NS(gearShifter="drive", vEgo=20.0, aEgo=0.0, steeringPressed=False, gasPressed=False, brakePressed=False),
        "carControl": NS(enabled=True, latActive=True, longActive=True),
        "selfdriveState": NS(enabled=True),
      })
      self.valid = {"carState": True, "carControl": True, "selfdriveState": True, "controlsState": False}
      self.updated = {"carState": True}
      self.recv_frame = {"carState": 0}

  sm = FakeSM()
  monkeypatch.setattr(ui_state, "started", True)
  monkeypatch.setattr(ui_state, "sm", sm)
  monkeypatch.setattr(ui_state, "CP", NS(carFingerprint="GENESIS_G80_2ND_GEN_FL"))

  t_box = [100.0]
  monkeypatch.setattr(augmented_road_view.time, "monotonic", lambda: t_box[0])
  monkeypatch.setattr(augmented_road_view.time, "time", lambda: 1795430000.0 + t_box[0])

  # 1) Short trip: 20m -> P does not trigger popup
  for i in range(1, 5):
    t_box[0] = 100.0 + i * 0.5
    sm.recv_frame["carState"] = i
    sm["carState"].vEgo = 5.0
    view._update_drive_report()
  sm.recv_frame["carState"] = 5
  sm["carState"].gearShifter = "park"
  sm["carState"].vEgo = 0.0
  view._update_drive_report()
  assert pushed == []

  # 2) Valid trip: > 300m -> P saves & pushes DriveReportDialog
  sm["carState"].gearShifter = "drive"
  sm["carState"].vEgo = 20.0
  for i in range(6, 30):
    t_box[0] = 200.0 + (i - 6) * 1.0
    sm.recv_frame["carState"] = i
    view._update_drive_report()
  t_box[0] = 225.0
  sm.recv_frame["carState"] = 30
  sm["carState"].gearShifter = "park"
  sm["carState"].vEgo = 0.0
  view._update_drive_report()

  assert len(pushed) == 1
  assert isinstance(pushed[0], DriveReportDialog)
  assert len(view._drive_report_store.list_reports()) == 1


def test_dialog_enlarged_fonts_and_saved_report_history_browser(tmp_path, mock_raylib):
  store = DriveReportStore(base_dir=tmp_path)
  for idx in range(7):
    rep = _sample_report()
    rep["report_id"] = f"20261124_08000{idx}"
    rep["ended_at"] = 1795500000.0 + idx * 600.0
    rep["time_range_label"] = f"2026-11-24 08:0{idx} ~ 08:1{idx}"
    rep["score"] = 70 + idx * 4
    rep["distance_km"] = 10.0 + idx
    store.save_report(rep)

  latest = store.get_report("20261124_080006")
  dialog = DriveReportDialog(latest, store=store)

  # 1) Check enlarged font sizes on Page 0 / Page 1 / Page 2
  mock_raylib.label_sizes.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  fs_p0 = dict(mock_raylib.label_sizes)
  assert fs_p0["31분 21초 (6회)"] >= 44
  assert fs_p0["자동주행"] >= 34
  assert fs_p0["오파 활성 누적"] >= 26

  dialog.set_page(1)
  mock_raylib.label_sizes.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  fs_p1 = dict(mock_raylib.label_sizes)
  assert fs_p1["38.5 km/h"] >= 60
  assert fs_p1["가감속 부드러움 (종방향)"] >= 34

  dialog.set_page(2)
  mock_raylib.label_sizes.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  fs_p2 = dict(mock_raylib.label_sizes)
  assert fs_p2["18:34  [수동]  54 -> 12 km/h"] >= 30

  # 2) Open history list via Page 3 button ("저장 목록 >") and verify pagination + load
  btn_hist = dialog._btn_page3_history
  dialog._handle_mouse_release(MousePos(btn_hist.x + 10, btn_hist.y + 10))
  assert dialog.history_mode is True
  assert dialog.history_page == 0

  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  assert len(dialog._history_row_rects) == 5
  assert any("저장된 주행 리포트 목록" in txt for _, txt in mock_raylib.labels)

  # Go to page 2 of history (2 oldest reports) and click one to load it
  dialog._handle_mouse_release(MousePos(dialog._btn_next.x + 10, dialog._btn_next.y + 10))
  assert dialog.history_page == 1
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  assert len(dialog._history_row_rects) == 2

  row_rect, chosen_id = dialog._history_row_rects[1]
  dialog._handle_mouse_release(MousePos(row_rect.x + 20, row_rect.y + 20))
  assert dialog.history_mode is False
  assert dialog.page == 0
  assert dialog._report["report_id"] == chosen_id


def test_mini_hud_blinks_active_channel_and_dims_inactive(mock_raylib):
  hud = DriveReportMiniHud()
  live_stats = {
    "trip_started": True,
    "gear": "drive",
    "items": [
      {"key": "auto", "label": "자동주행", "seconds": 125.0, "time_text": "02분05초", "pct": 62.5, "active": True},
      {"key": "steer", "label": "수동조향", "seconds": 30.0, "time_text": "00분30초", "pct": 15.0, "active": False},
      {"key": "gas", "label": "수동가속", "seconds": 25.0, "time_text": "00분25초", "pct": 12.5, "active": False},
      {"key": "brake", "label": "수동감속", "seconds": 20.0, "time_text": "00분20초", "pct": 10.0, "active": False},
    ],
  }

  mock_raylib.textures.clear()
  mock_raylib.label_sizes.clear()
  rect = hud.render(rl.Rectangle(0, 0, 2160, 1080), live_stats, now_t=0.0)
  assert rect.x >= 2160 * 0.72 and rect.y > 700
  assert rect.width <= 570.0
  assert 2160.0 - (rect.x + rect.width) <= 12.0
  mini_sizes = dict(mock_raylib.label_sizes)
  assert mini_sizes["자동주행 02분05초(62.5%)"] >= 36
  assert mini_sizes["수동조향 00분30초(15.0%)"] >= 33
  texts = [s[1] for s in hud._last_draw_state]
  assert texts == [
    "자동주행 02분05초(62.5%)",
    "수동조향 00분30초(15.0%)",
    "수동가속 00분25초(12.5%)",
    "수동감속 00분20초(10.0%)",
  ]
  # Active logo keeps full RGB color; inactive logos are gray-tinted & muted
  by_asset = {asset: tint for asset, tint in mock_raylib.textures}
  assert (by_asset[ICON_AUTO].r, by_asset[ICON_AUTO].g, by_asset[ICON_AUTO].b) == (255, 255, 255)
  assert by_asset[ICON_AUTO].a >= 170
  assert by_asset[ICON_STEER].a <= 120 and by_asset[ICON_STEER].r < 160
  assert by_asset[ICON_GAS].a <= 120 and by_asset[ICON_BRAKE].a <= 120

  # Active channel alpha varies with time (blinking glow)
  alphas = []
  for t in (0.0, 0.17, 0.35, 0.52):
    hud.render(rl.Rectangle(0, 0, 2160, 1080), live_stats, now_t=t)
    alphas.append(hud._last_draw_state[0][3])
  assert len(set(alphas)) >= 2


def test_mini_hud_tap_in_park_and_home_button_open_history(tmp_path, mock_raylib, monkeypatch):
  monkeypatch.setenv("DRIVE_REPORTS_DIR", str(tmp_path))
  store = DriveReportStore(base_dir=tmp_path)
  store.save_report(_sample_report())

  pushed = []
  monkeypatch.setattr(gui_app, "push_widget", lambda w: pushed.append(w))

  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._drive_report_tracker = DriveReportTracker()
  view._drive_report_store = store
  view._drive_report_mini_hud = DriveReportMiniHud()
  view._drive_report_dialog = None
  view._view_3d_button = NS(is_pressed=False, rect=rl.Rectangle(0, 0, 0, 0))
  view._hud_renderer = NS(user_interacting=lambda: False)
  clicks = []
  view._click_callback = lambda: clicks.append(True)

  class FakeSM(dict):
    def __init__(self):
      super().__init__({"carState": NS(gearShifter="drive", vEgo=15.0, aEgo=0.0)})
      self.valid = {"carState": True}

  sm = FakeSM()
  monkeypatch.setattr(ui_state, "sm", sm)

  hud_rect = view._drive_report_mini_hud.render(rl.Rectangle(0, 0, 2160, 1080), view._drive_report_tracker.get_live_stats(), now_t=1.0)
  tap_pos = MousePos(hud_rect.x + 20, hud_rect.y + 20)

  # Tapping mini HUD during D must not toggle sidebar or open modal
  view._handle_mouse_press(tap_pos)
  view._handle_mouse_release(tap_pos)
  assert clicks == []
  assert pushed == []

  # Tapping mini HUD in Park opens DriveReportDialog directly in history mode
  sm["carState"].gearShifter = "park"
  view._handle_mouse_release(tap_pos)
  assert len(pushed) == 1
  assert isinstance(pushed[0], DriveReportDialog)
  assert pushed[0].history_mode is True

  # HomeLayout header button also opens DriveReportDialog in history mode
  pushed.clear()
  home = HomeLayout.__new__(HomeLayout)
  Widget.__init__(home)
  home.update_available = False
  home.alert_count = 0
  home.current_state = 0
  home._version_text = "openpilot"
  home._drive_report_dialog = None
  home.header_rect = rl.Rectangle(40, 40, 1500, 80)
  home.update_notif_rect = rl.Rectangle(0, 0, 200, 70)
  home.alert_notif_rect = rl.Rectangle(0, 0, 220, 70)
  home.drive_report_btn_rect = rl.Rectangle(40, 50, 240, 70)
  mock_raylib.texts.clear()
  home._render_header()
  assert any("주행 리포트" in t for t in mock_raylib.texts)
  home._handle_mouse_release(MousePos(60, 70))
  assert len(pushed) == 1
  assert isinstance(pushed[0], DriveReportDialog)
  assert pushed[0].history_mode is True


def test_mini_hud_renders_across_ar_3d_and_vr_modes(mock_raylib, monkeypatch):
  rendered_modes = []

  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._refresh_plot_mode = lambda _t: None
  view._update_drive_report = lambda: None
  view._render_diagnostics = NS(start=lambda: None, call=lambda name, fn, *a, **kw: fn(*a, **kw), finish=lambda: None)
  view._suppress_camera_for_cluster = False
  view._switch_stream_if_needed = lambda _sm: None
  view._update_calibration = lambda: None
  view.is_view_3d_night_mode = lambda: False
  view._render_3d_view_background = lambda *a, **kw: None
  view._overlay_state = NS(update=lambda *a, **kw: None)
  view.client = None
  monkeypatch.setattr(augmented_road_view.CameraView, "stream_type", 0)
  view.model_renderer = NS(set_view_mode=lambda *a, **kw: None, render=lambda *a, **kw: None)
  view._hud_renderer = NS(set_view_3d_theme=lambda *a, **kw: None, render=lambda *a, **kw: None)
  view.alert_renderer = NS(render=lambda *a, **kw: None, get_alert=lambda _sm: None)
  view.driver_state_renderer = NS(draw_onroad=lambda *a, **kw: None)
  view._draw_border_carrot = lambda *a, **kw: None
  view._pm = NS(send=lambda *a, **kw: None)
  view._plot_mode = 0
  view._drive_report_tracker = DriveReportTracker()
  view._drive_report_dialog = None
  view._drive_report_mini_hud = DriveReportMiniHud()

  orig_render = view._drive_report_mini_hud.render

  def _spy_render(rect, stats, now_t=None):
    rendered_modes.append(view._view_3d_button.view_mode)
    return orig_render(rect, stats, now_t=0.0)

  view._drive_report_mini_hud.render = _spy_render

  monkeypatch.setattr(ui_state, "started", True)
  monkeypatch.setattr(ui_state, "sm", {})
  monkeypatch.setattr(augmented_road_view, "draw_vr_background", lambda *a, **kw: None)
  monkeypatch.setattr(augmented_road_view.CameraView, "_render", lambda *a, **kw: None)
  monkeypatch.setattr(augmented_road_view.messaging, "new_message", lambda *a, **kw: NS(uiDebug=NS()))
  monkeypatch.setattr(rl, "begin_scissor_mode", lambda *a: None)
  monkeypatch.setattr(rl, "end_scissor_mode", lambda: None)
  monkeypatch.setattr(gui_app, "is_recording", lambda: False)

  for vm in (0, 1, 2):  # 0=AR, 1=3D, 2=VR
    view._view_3d_button = NS(view_mode=vm, view_3d_mode=(vm == 1), render=lambda *a, **kw: None)
    view._render(rl.Rectangle(0, 0, 2160, 1080))

  assert rendered_modes == [0, 1, 2]


def test_dialog_renders_tab4_model_health_without_overlap_and_road_view_tracks_model_v2(tmp_path, mock_raylib, monkeypatch):
  from openpilot.selfdrive.carrot.model_health import ModelHealthStore, ModelHealthTracker, write_model_runtime_info

  write_model_runtime_info({
    "model_name": "Scarab",
    "checkpoint": "22843c35-4236-4971-bc3b-934fb0cddfc2/40960/b387361f-2abe-4fd3-b341-2f920dcd4aea/1",
    "backend": "QCOM",
    "camera_size": [1928, 1208],
    "worker_affinity": [7],
    "worker_priority": 54,
    "started_ts": 100.0,
  }, base_dir=tmp_path)

  health_store = ModelHealthStore(base_dir=tmp_path)
  health_tracker = ModelHealthTracker(store=health_store, min_pass_frames=5)
  for i in range(6):
    snap = health_tracker.update(
      float(i),
      NS(modelExecutionTime=0.032, frameDropPerc=0.0, action=NS(desiredCurvature=0.001, desiredAcceleration=0.1)),
      odom_valid=True,
      live_pose=NS(inputsOK=True, sensorsOK=True, posenetOK=True),
      pose_valid=True,
      gear="park",
      wall_t=200.0 + i,
    )
  health_store.save_health(snap)

  # Even with zero saved trip reports, opening Dialog and clicking Tab 4 works cleanly
  dialog = DriveReportDialog(None, store=DriveReportStore(base_dir=tmp_path), model_health_store=health_store, initial_history=True)
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  tab4 = dialog._tab_rects[3]
  assert tab4.y + tab4.height < dialog._btn_history.y

  dialog._handle_mouse_release(MousePos(tab4.x + 10, tab4.y + 10))
  assert dialog.history_mode is False
  assert dialog.page == 3

  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts_p4 = [t for _, t in mock_raylib.labels]
  assert any("Scarab · QCOM  자동 진단" in t for t in texts_p4)
  assert any("정상 (PASS)" in t for t in texts_p4)
  assert any("평균 32.0ms" in t for t in texts_p4)

  # Verify AugmentedRoadView._update_model_health processes live modelV2 and embeds model_health into trip reports
  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._drive_report_store = DriveReportStore(base_dir=tmp_path)
  view._drive_report_tracker = DriveReportTracker(min_distance_m=300.0, min_duration_s=60.0)
  view._model_health_store = health_store
  view._model_health_tracker = ModelHealthTracker(store=health_store, min_pass_frames=2)
  view._last_model_health_frame = -1
  view._last_model_health_save_t = 0.0
  view._drive_report_dialog = None

  class FakeSM(dict):
    def __init__(self):
      super().__init__({
        "modelV2": NS(modelExecutionTime=0.031, frameDropPerc=0.0, action=NS(desiredCurvature=0.0, desiredAcceleration=0.0)),
        "cameraOdometry": NS(),
        "livePose": NS(inputsOK=True, sensorsOK=True, posenetOK=True),
        "carState": NS(gearShifter="park"),
      })
      self.valid = {"modelV2": True, "cameraOdometry": True, "livePose": True, "carState": True}
      self.updated = {"modelV2": True}
      self.seen = {"modelV2": True, "cameraOdometry": True, "livePose": True}
      self.recv_frame = {"modelV2": 10}

  sm = FakeSM()
  monkeypatch.setattr(ui_state, "started", True)
  monkeypatch.setattr(ui_state, "sm", sm)
  for f in (10, 11, 12):
    sm.recv_frame["modelV2"] = f
    view._update_model_health()
  assert view._model_health_tracker.frames_total == 3
  assert view._model_health_tracker.snapshot()["status"] == "PASS"

  monkeypatch.setattr(gui_app, "push_widget", lambda w: None)
  view._save_drive_report({"report_id": "20261216_120000", "ended_at": 100.0, "score": 95, "grade": "S"}, show_dialog=False)
  saved = view._drive_report_store.get_report("20261216_120000")
  assert saved is not None and saved["model_health"]["status"] == "PASS"


def test_plot_layout_top_center_model_label_and_dynamic_tab4_title(tmp_path, mock_raylib):
  from openpilot.selfdrive.carrot.model_health import ModelHealthStore, ModelHealthTracker, write_model_runtime_info
  from openpilot.selfdrive.ui.onroad.hud_renderer import PlotRenderer

  # 1) PlotRenderer places plot centered at top-center, clear of logo medallion above and lead car below
  plot = PlotRenderer()
  rect = rl.Rectangle(30, 30, 2100, 1020)
  x_base, y_base, plot_dx, plot_h = plot.compute_plot_layout(rect)
  plot_w = plot_dx * plot.PLOT_MAX
  assert abs((x_base + plot_w / 2.0) - (rect.x + rect.width / 2.0)) < 1.0
  assert y_base >= 230.0
  assert y_base + plot_h <= 450.0

  # 2) Top-center label reflects Scarab/OP1.0 and CD210/Carrot from cached runtime
  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._model_health_tracker = ModelHealthTracker(store=ModelHealthStore(base_dir=tmp_path))
  write_model_runtime_info({"model_name": "Scarab", "backend": "QCOM", "longitudinal_mode": 1}, base_dir=tmp_path)
  assert view._get_top_center_model_label() == "Scarab · OP1.0"

  write_model_runtime_info({"model_name": "CD210", "backend": "QCOM", "longitudinal_mode": 0}, base_dir=tmp_path)
  view._model_health_tracker._runtime_cache = {}
  assert view._get_top_center_model_label() == "CD210 · Carrot"

  # 3) Tab 4 title dynamically shows CD210 when CD210 is active
  dialog = DriveReportDialog(None, store=DriveReportStore(base_dir=tmp_path), model_health_store=ModelHealthStore(base_dir=tmp_path))
  dialog.set_page(3)
  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts = [t for _, t in mock_raylib.labels]
  assert any("4. 주행 모델 자동 점검 (CD210)" in t for t in texts)


def test_top_center_mode_button_switches_only_in_park_and_shows_popup_otherwise(mock_raylib, monkeypatch, tmp_path):
  from openpilot.selfdrive.ui.onroad import augmented_road_view
  from openpilot.selfdrive.carrot.model_health import ModelHealthStore, ModelHealthTracker, write_model_runtime_info

  state = {"mode": 0, "cycle_requested": False, "started": True, "engaged": False, "gear": "drive", "vEgo": 8.0, "sidebar_clicks": 0}
  popups = []

  class FakeParams:
    def get_int(self, key):
      return state["mode"] if key == "LongitudinalControlMode" else 0

    def put_int(self, key, val):
      if key == "LongitudinalControlMode":
        state["mode"] = int(val)

    def put_bool(self, key, val):
      if key == "OnroadCycleRequested":
        state["cycle_requested"] = bool(val)

  class FakeSM:
    def __init__(self):
      self.valid = {"carState": True}

    def __getitem__(self, key):
      return NS(gearShifter=state["gear"], vEgo=state["vEgo"])

  fake_ui = NS(started=True, engaged=False, params=FakeParams(), sm=FakeSM())
  fake_gui = NS(
    push_widget=lambda w: popups.append(w),
    pop_widget=lambda: None,
    font=lambda _w: None,
  )

  monkeypatch.setattr(augmented_road_view, "ui_state", fake_ui)
  monkeypatch.setattr(augmented_road_view, "gui_app", fake_gui)
  monkeypatch.setattr(augmented_road_view, "measure_text_cached", lambda font, text, size: rl.Vector2(len(str(text)) * 12, size))
  monkeypatch.setattr(augmented_road_view, "draw_text_ui_style", lambda *args, **kwargs: None)
  monkeypatch.setattr(
    augmented_road_view,
    "alert_dialog",
    lambda msg, button_text="OK": NS(message=msg, button_text=button_text, _callback=None),
  )

  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._model_health_tracker = ModelHealthTracker(store=ModelHealthStore(base_dir=tmp_path))
  view._long_mode_button_rect = rl.Rectangle(0, 0, 0, 0)
  view._long_mode_switching_until = 0.0
  view._long_mode_alert_open = False
  view._drive_report_mini_hud = None
  view._view_3d_button = NS(is_pressed=False, rect=rl.Rectangle(0, 0, 0, 0))
  view._hud_renderer = NS(user_interacting=lambda: False)
  view._click_callback = lambda: state.__setitem__("sidebar_clicks", state["sidebar_clicks"] + 1)

  write_model_runtime_info({"model_name": "Scarab", "backend": "QCOM", "longitudinal_mode": 0}, base_dir=tmp_path)
  badge = view._get_top_center_model_label()
  view._draw_top_center_mode_button(30.0, 30.0, 2100.0, badge, "", 30.0)
  rect = view._long_mode_button_rect
  assert rect.width > 0 and rect.height > 0

  tap = MousePos(rect.x + rect.width / 2.0, rect.y + rect.height / 2.0)

  # 1) Driving in D: suppresses sidebar click, shows Park popup, does NOT switch mode
  view._handle_mouse_press(tap)
  assert state["sidebar_clicks"] == 0
  view._handle_mouse_release(tap)
  assert len(popups) == 1
  assert "P(주차)" in popups[-1].message
  assert state["mode"] == 0
  assert state["cycle_requested"] is False
  popups[-1]._callback(None)

  # 2) Engaged in Park: shows disengage popup, does NOT switch mode
  state["gear"] = "park"
  state["vEgo"] = 0.0
  fake_ui.engaged = True
  view._handle_mouse_release(tap)
  assert len(popups) == 2
  assert "해제" in popups[-1].message
  assert state["mode"] == 0
  assert state["cycle_requested"] is False
  popups[-1]._callback(None)

  # 3) Park & disengaged: toggles 0 -> 1 and triggers soft reset without popup
  fake_ui.engaged = False
  view._handle_mouse_release(tap)
  assert len(popups) == 2
  assert state["mode"] == 1
  assert state["cycle_requested"] is True

  # 4) Park & disengaged again after cooldown: toggles 1 -> 0 and triggers soft reset
  view._long_mode_switching_until = 0.0
  state["cycle_requested"] = False
  view._handle_mouse_release(tap)
  assert len(popups) == 2
  assert state["mode"] == 0
  assert state["cycle_requested"] is True


def test_top_center_mode_button_draws_equal_size_comma_and_carrot_logos(mock_raylib, monkeypatch, tmp_path):
  from openpilot.selfdrive.ui.onroad import augmented_road_view
  from openpilot.selfdrive.carrot.model_health import ModelHealthStore, ModelHealthTracker, write_model_runtime_info

  loaded_paths = []
  texture_draws = []
  rounded_draws = []

  class FakeTex:
    def __init__(self, path, width, height):
      self.path = path
      self.width = width
      self.height = height

  def fake_texture(path):
    loaded_paths.append(path)
    if "comma_icon" in path:
      return FakeTex(path, 71, 128)
    return FakeTex(path, 96, 96)

  monkeypatch.setattr(
    augmented_road_view.rl,
    "draw_texture_pro",
    lambda tex, src, dst, origin, rot, tint: texture_draws.append((tex.path, src, dst, tint)),
    raising=False,
  )
  orig_rounded = augmented_road_view.rl.draw_rectangle_rounded
  monkeypatch.setattr(
    augmented_road_view.rl,
    "draw_rectangle_rounded",
    lambda rect, roundness, segs, color: (rounded_draws.append((rect, roundness, color)), orig_rounded(rect, roundness, segs, color)),
  )

  fake_ui = NS(started=True, engaged=False, params=NS(get_int=lambda _k: 0), sm=None)
  fake_gui = NS(
    push_widget=lambda _w: None,
    pop_widget=lambda: None,
    font=lambda _w: None,
    texture=fake_texture,
  )
  monkeypatch.setattr(augmented_road_view, "ui_state", fake_ui)
  monkeypatch.setattr(augmented_road_view, "gui_app", fake_gui)
  monkeypatch.setattr(augmented_road_view, "measure_text_cached", lambda font, text, size: rl.Vector2(len(str(text)) * 12, size))
  monkeypatch.setattr(augmented_road_view, "draw_text_ui_style", lambda *args, **kwargs: None)

  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._model_health_tracker = ModelHealthTracker(store=ModelHealthStore(base_dir=tmp_path))
  view._long_mode_button_rect = rl.Rectangle(0, 0, 0, 0)
  view._long_mode_switching_until = 0.0
  view._long_mode_alert_open = False
  view._long_mode_logo_textures = {}

  # Carrot mode (0)
  write_model_runtime_info({"model_name": "Scarab", "backend": "QCOM", "longitudinal_mode": 0}, base_dir=tmp_path)
  badge0 = view._get_top_center_model_label()
  view._draw_top_center_mode_button(30.0, 30.0, 2100.0, badge0, "", 30.0)
  carrot_medallion = rounded_draws[-1][0]
  carrot_tex_path, _, carrot_dst, _ = texture_draws[-1]
  assert carrot_tex_path == "icons/carrot_web.png"
  assert carrot_medallion.width == pytest.approx(112.0)
  assert carrot_medallion.height == pytest.approx(112.0)
  assert carrot_dst.width == pytest.approx(76.0)
  assert carrot_dst.height == pytest.approx(76.0)
  # Medallion center falls inside clickable _long_mode_button_rect
  hit_rect = view._long_mode_button_rect
  assert rl.check_collision_point_rec(
    MousePos(carrot_medallion.x + carrot_medallion.width / 2.0, carrot_medallion.y + carrot_medallion.height / 2.0),
    hit_rect,
  )

  # OP 1.0 mode (1)
  write_model_runtime_info({"model_name": "Scarab", "backend": "QCOM", "longitudinal_mode": 1}, base_dir=tmp_path)
  view._model_health_tracker = ModelHealthTracker(store=ModelHealthStore(base_dir=tmp_path))
  badge1 = view._get_top_center_model_label()
  view._draw_top_center_mode_button(30.0, 30.0, 2100.0, badge1, "", 30.0)
  comma_medallion = rounded_draws[-1][0]
  comma_tex_path, _, comma_dst, _ = texture_draws[-1]
  assert comma_tex_path == "icons_mici/settings/comma_icon.png"
  # Identical medallion size and exact same position as Carrot mode
  assert comma_medallion.x == pytest.approx(carrot_medallion.x)
  assert comma_medallion.y == pytest.approx(carrot_medallion.y)
  assert comma_medallion.width == pytest.approx(carrot_medallion.width)
  assert comma_medallion.height == pytest.approx(carrot_medallion.height)
  # Aspect ratio of comma_icon.png (71x128) preserved inside medallion
  assert (comma_dst.width / comma_dst.height) == pytest.approx(71.0 / 128.0, rel=1e-3)
  assert comma_dst.height == pytest.approx(72.0)
  assert loaded_paths == ["icons/carrot_web.png", "icons_mici/settings/comma_icon.png"]


def test_control_precision_tracker_forwarding_and_tab5(tmp_path, mock_raylib, monkeypatch):
  tracker = DriveReportTracker(vehicle_name="GENESIS G80", min_distance_m=10.0, min_duration_s=5.0)
  dt = 0.2

  def make_step(
    t, *, v, a, a_tgt=0.0, a_out=0.0, lead_ok=False, d_rel=20.0, v_rel=0.0, a_lead=0.0,
    actual_lat=0.0, desired_lat=0.0, sat=False, torque_out=0.2, angle_off=0.5, gear="drive",
  ):
    cs = NS(gearShifter=gear, vEgo=v, aEgo=a, steeringPressed=False, gasPressed=False, brakePressed=False)
    cc = NS(enabled=True, latActive=True, longActive=True, actuators=NS(accel=a_out))
    sd = NS(enabled=True)
    ts = NS(actualLateralAccel=actual_lat, desiredLateralAccel=desired_lat, output=torque_out, saturated=sat)
    ctrl = NS(curvature=0.002, lateralControlState=NS(torqueState=ts))
    lp = NS(accels=[a_tgt])
    rs = NS(leadOne=NS(status=lead_ok, dRel=d_rel, vRel=v_rel, aLeadK=a_lead))
    lparam = NS(angleOffsetDeg=angle_off)
    return tracker.update(t, cs, cc, sd, ctrl, wall_t=1000.0 + t, longitudinal_plan=lp, radar_state=rs, live_parameters=lparam)

  t = 0.0
  # Kick off trip out of park
  make_step(t, v=1.0, a=0.2)
  # 1) Accel tracking (a_tgt=1.0, a=0.5 -> err=-0.5; a_out=0.8 -> err_out=-0.3)
  for _ in range(5):
    t += dt
    make_step(t, v=8.0, a=0.5, a_tgt=1.0, a_out=0.8)
  # 2) Decel tracking (a_tgt=-1.0, a=-0.6 -> err=0.4)
  for _ in range(5):
    t += dt
    make_step(t, v=8.0, a=-0.6, a_tgt=-1.0, a_out=-0.8)
  # 3) Two-stage stop sequence inside 0.30..4.5 m/s: decel -> release -> decel
  t += dt
  make_step(t, v=2.0, a=-0.7, a_tgt=-0.7, a_out=-0.7)
  t += dt
  make_step(t, v=1.5, a=-0.1, a_tgt=-0.1, a_out=-0.1)
  t += dt
  make_step(t, v=1.2, a=-0.65, a_tgt=-0.65, a_out=-0.65)
  # 4) Departure delay from standstill: target>=0.30 at t_dep, responds 0.4s later
  t += dt
  make_step(t, v=0.0, a=0.0, a_tgt=0.5)
  t += dt
  make_step(t, v=0.0, a=0.0, a_tgt=0.5)
  t += dt
  make_step(t, v=0.2, a=0.35, a_tgt=0.5)
  # 5) Lead decel reaction (0.4s) and lead accel reaction (0.2s) with v_rel=1.0
  t += dt
  make_step(t, v=10.0, a=0.0, a_tgt=0.0, lead_ok=True, d_rel=25.0, v_rel=1.0, a_lead=0.0)
  t += dt
  make_step(t, v=10.0, a=0.0, a_tgt=0.0, lead_ok=True, d_rel=25.0, v_rel=1.0, a_lead=-0.9)
  t += dt
  make_step(t, v=10.0, a=0.0, a_tgt=-0.1, lead_ok=True, d_rel=24.0, v_rel=1.0, a_lead=-0.9)
  t += dt
  make_step(t, v=10.0, a=-0.4, a_tgt=-0.5, lead_ok=True, d_rel=23.0, v_rel=1.0, a_lead=-0.9)
  t += dt
  make_step(t, v=10.0, a=0.0, a_tgt=0.0, lead_ok=True, d_rel=23.0, v_rel=1.0, a_lead=0.0)
  t += dt
  make_step(t, v=10.0, a=0.0, a_tgt=0.0, lead_ok=True, d_rel=24.0, v_rel=1.0, a_lead=0.8)
  t += dt
  make_step(t, v=10.0, a=0.3, a_tgt=0.4, lead_ok=True, d_rel=25.0, v_rel=1.0, a_lead=0.8)
  # 6) Corner oscillation + saturation + angle offset
  for idx, err in enumerate((0.4, -0.4, 0.4, -0.4, 0.4)):
    t += dt
    make_step(
      t, v=12.0, a=0.0, a_tgt=0.0,
      desired_lat=1.0, actual_lat=1.0 + err,
      sat=(idx % 2 == 0), torque_out=0.98 if (idx % 2 == 0) else 0.4,
      angle_off=1.0,
    )
  # Finalize by shifting to park
  t += dt
  report = make_step(t, v=0.0, a=0.0, gear="park")
  assert report is not None
  cp = report["control_precision"]
  assert cp["has_data"] is True

  lg = cp["longitudinal"]
  # Accel: 5x err=-0.5 plus 1x err=-0.1 during lead accel step -> sqrt(1.26/6) ~= 0.46
  assert lg["accel_track_err_rms"] == pytest.approx(0.46, abs=0.02)
  # Decel: 5x err=0.4, 2x err=0.0 (two-stage stop), 1x err=0.1 (lead decel) -> sqrt(0.81/8) ~= 0.32
  assert lg["decel_track_err_rms"] == pytest.approx(0.32, abs=0.02)
  assert lg["act_track_err_rms"] > 0.0
  assert lg["two_stage_stop_count"] == 1
  assert lg["departure_count"] == 1
  assert lg["departure_delay_avg_s"] == pytest.approx(0.4, abs=0.02)

  lf = cp["lead_follow"]
  assert lf["follow_time_s"] > 0.0
  assert lf["follow_ratio_pct"] > 0.0
  assert lf["v_rel_rms"] == pytest.approx(1.0, abs=0.01)
  assert lf["decel_event_count"] == 1
  assert lf["decel_reaction_avg_s"] == pytest.approx(0.4, abs=0.02)
  assert lf["accel_event_count"] == 1
  assert lf["accel_reaction_avg_s"] == pytest.approx(0.2, abs=0.02)

  lt = cp["lateral"]
  assert lt["curve_lat_err_rms"] == pytest.approx(0.4, abs=0.01)
  assert lt["saturation_pct"] > 0.0
  assert lt["oscillation_count"] == 1
  assert lt["angle_offset_avg_deg"] > 0.5

  # Verify AugmentedRoadView._update_drive_report forwards longitudinalPlan, radarState, liveParameters
  captured = {}
  view = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
  view.close = lambda: None
  view._drive_report_store = DriveReportStore(base_dir=tmp_path)
  view._drive_report_dialog = None
  view._last_drive_report_car_frame = -1
  view._drive_report_tracker = NS(
    vehicle_name="GENESIS",
    update=lambda *args, **kwargs: (captured.update(kwargs), None)[1],
  )
  sentinel_lp = NS(accels=[0.5])
  sentinel_rs = NS(leadOne=NS(status=True))
  sentinel_lparam = NS(angleOffsetDeg=0.3)

  class FakeSM(dict):
    def __init__(self):
      super().__init__({
        "carState": NS(gearShifter="drive", vEgo=10.0, aEgo=0.2),
        "carControl": NS(enabled=True, latActive=True, longActive=True),
        "selfdriveState": NS(enabled=True),
        "controlsState": NS(curvature=0.0),
        "longitudinalPlan": sentinel_lp,
        "radarState": sentinel_rs,
        "liveParameters": sentinel_lparam,
      })
      self.valid = {k: True for k in self}
      self.updated = {"carState": True}
      self.recv_frame = {"carState": 7}

  monkeypatch.setattr(augmented_road_view, "ui_state", NS(started=True, sm=FakeSM(), CP=None))
  view._update_drive_report()
  assert captured["longitudinal_plan"] is sentinel_lp
  assert captured["radar_state"] is sentinel_rs
  assert captured["live_parameters"] is sentinel_lparam

  # Verify DriveReportDialog renders 5 non-overlapping tabs and Tab 5 precision cards + empty fallback
  dialog = DriveReportDialog(report, store=DriveReportStore(base_dir=tmp_path))
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  assert len(dialog._tab_rects) == 5
  tab5 = dialog._tab_rects[4]
  assert tab5.y + tab5.height < dialog._btn_history.y

  dialog._handle_mouse_release(MousePos(tab5.x + 10, tab5.y + 10))
  assert dialog.page == 4
  mock_raylib.labels.clear()
  dialog._render(rl.Rectangle(0, 0, 2160, 1080))
  texts_p5 = [t for _, t in mock_raylib.labels]
  assert any("가감속 응답 · 정차 품질" in t for t in texts_p5)
  assert any("선행차 추종 반응성" in t for t in texts_p5)
  assert any("코너 조향 안정성" in t for t in texts_p5)
  assert any("2단 정지 1회" in t for t in texts_p5)

  # Empty state when control_precision is absent
  dialog_empty = DriveReportDialog({"report_id": "old", "score": 80, "grade": "B"}, store=DriveReportStore(base_dir=tmp_path))
  dialog_empty._page = 4
  mock_raylib.labels.clear()
  dialog_empty._render(rl.Rectangle(0, 0, 2160, 1080))
  assert any("제어 정밀도 분석 데이터가 아직 없습니다." in t for _, t in mock_raylib.labels)


def test_two_stage_stop_excludes_crawl_and_rebound_keeps_real_stop():
  def _run(steps):
    tracker = DriveReportTracker(vehicle_name="GENESIS G80", min_distance_m=10.0, min_duration_s=5.0)
    t = 0.0
    dt = 0.2
    cs0 = NS(gearShifter="drive", vEgo=1.0, aEgo=0.0, steeringPressed=False, gasPressed=False, brakePressed=False)
    cc0 = NS(enabled=True, latActive=True, longActive=True, actuators=NS(accel=0.0))
    sd0 = NS(enabled=True)
    ctrl0 = NS(curvature=0.0, lateralControlState=NS(torqueState=NS(actualLateralAccel=0.0, desiredLateralAccel=0.0, output=0.0, saturated=False)))
    lp0 = NS(accels=[0.0])
    lparam0 = NS(angleOffsetDeg=0.0)
    tracker.update(t, cs0, cc0, sd0, ctrl0, wall_t=1000.0 + t, longitudinal_plan=lp0, radar_state=NS(leadOne=NS(status=False)), live_parameters=lparam0)
    for _ in range(30):
      t += dt
      cs_m = NS(gearShifter="drive", vEgo=6.0, aEgo=0.0, steeringPressed=False, gasPressed=False, brakePressed=False)
      tracker.update(t, cs_m, cc0, sd0, ctrl0, wall_t=1000.0 + t, longitudinal_plan=lp0, radar_state=NS(leadOne=NS(status=False)), live_parameters=lparam0)
    for v, a, lead_ok, v_rel, a_lead in steps:
      t += dt
      cs = NS(gearShifter="drive", vEgo=v, aEgo=a, steeringPressed=False, gasPressed=False, brakePressed=False)
      rs = NS(leadOne=NS(status=lead_ok, dRel=8.0, vRel=v_rel, aLeadK=a_lead))
      tracker.update(t, cs, cc0, sd0, ctrl0, wall_t=1000.0 + t, longitudinal_plan=lp0, radar_state=rs, live_parameters=lparam0)
    t += dt
    rep = tracker.update(t, NS(gearShifter="park", vEgo=0.0, aEgo=0.0, steeringPressed=False, gasPressed=False, brakePressed=False), cc0, sd0, ctrl0, wall_t=1000.0 + t)
    assert rep is not None
    return rep["control_precision"]["longitudinal"]["two_stage_stop_count"]

  # 1) Moving lead (>1.5 m/s) in traffic crawl must NOT count as two-stage stop
  assert _run([
    (3.0, -0.8, True, -0.5, -0.4),   # v_lead = 2.5 m/s
    (2.6, -0.05, True, -0.4, 0.1),   # v_lead = 2.2 m/s
    (2.4, -0.7, True, -0.5, -0.6),   # v_lead = 1.9 m/s
  ]) == 0

  # 2) Accelerating lead (a_lead > 0.25) must reset stop stage
  assert _run([
    (2.0, -0.7, True, -1.0, 0.0),    # v_lead = 1.0 m/s
    (1.8, -0.05, True, -0.8, 0.5),   # a_lead = 0.5 > 0.25 -> reset
    (1.6, -0.7, True, -0.8, 0.0),
  ]) == 0

  # 3) Ego speed rebound (> min_v + 0.35) must reset stop stage
  assert _run([
    (2.0, -0.7, True, -1.8, 0.0),    # min_v = 2.0
    (2.4, -0.05, True, -2.0, 0.0),   # rebound +0.40 > 0.35 -> reset
    (1.9, -0.7, True, -1.7, 0.0),
  ]) == 0

  # 4) Monotonic stop behind stopped lead (v_lead=0, a_lead=0) MUST still count
  assert _run([
    (2.2, -0.7, True, -2.2, 0.0),
    (1.8, -0.05, True, -1.8, 0.0),
    (1.4, -0.75, True, -1.4, 0.0),
    (0.0, 0.0, True, 0.0, 0.0),
  ]) == 1


