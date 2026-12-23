import time
import numpy as np
import pyray as rl
from openpilot.cereal import log, messaging
from msgq.visionipc import VisionStreamType
from openpilot.selfdrive.ui import UI_BORDER_SIZE, hmi_tokens as HMI
from openpilot.selfdrive.ui.carrot_param_cache import BorderParamSnapshot, TimedSnapshotCache, read_border_params
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.selfdrive.ui.onroad.alert_renderer import AlertRenderer
from openpilot.selfdrive.ui.onroad.driver_preview import DriverPreview
from openpilot.selfdrive.ui.onroad.hud_renderer import HudRenderer
from openpilot.selfdrive.ui.onroad.model_renderer import ModelRenderer
from openpilot.selfdrive.ui.render_diagnostics import RenderDiagnostics
from openpilot.selfdrive.ui.overlay_state import OverlayState
from openpilot.selfdrive.ui.onroad.cameraview import CameraView
from openpilot.selfdrive.ui.onroad.view_3d_button import View3dButton, VrCameraPresetButton, VIEW_MODE_VR
from openpilot.selfdrive.ui.onroad.view_vr_scene import draw_vr_background, VR_BIRD_POSE, VR_CHASE_POSE
from openpilot.selfdrive.carrot.drive_report import DriveReportStore, DriveReportTracker, normalize_gear_shifter
from openpilot.selfdrive.carrot.model_health import ModelHealthStore, ModelHealthTracker
from openpilot.selfdrive.controls.lib.longitudinal_mode import (
  LONGITUDINAL_MODE_CARROT,
  LONGITUDINAL_MODE_PARAM,
  LONGITUDINAL_MODE_STOCK_10,
  can_switch_longitudinal_mode,
  read_longitudinal_mode,
)
from openpilot.selfdrive.ui.onroad.drive_report_dialog import DriveReportDialog, DriveReportMiniHud
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_draw import draw_text_ui_style
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets.confirm_dialog import alert_dialog
from openpilot.common.transformations.camera import DEVICE_CAMERAS, DeviceCameraConfig, view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler

OpState = log.SelfdriveState.OpenpilotState
CALIBRATED = log.LiveCalibrationData.Status.calibrated
ROAD_CAM = VisionStreamType.VISION_STREAM_ROAD
WIDE_CAM = VisionStreamType.VISION_STREAM_WIDE_ROAD
DEFAULT_DEVICE_CAMERA = DEVICE_CAMERAS["tici", "ar0231"]

BORDER_COLORS = {
  UIStatus.DISENGAGED: rl.Color(*HMI.BORDER_DISENGAGED),  # Quiet Charcoal when disengaged
  UIStatus.OVERRIDE: rl.Color(*HMI.BORDER_OVERRIDE),      # Warm Ivory-dim when driver overrides
  UIStatus.ENGAGED: rl.Color(*HMI.ENGAGED),               # Ember #F0823E when Carrot engaged
}

WIDE_CAM_MAX_SPEED = 10.0  # m/s (22 mph)
ROAD_CAM_MIN_SPEED = 15.0  # m/s (34 mph)
INF_POINT = np.array([1000.0, 0.0, 0.0])


def is_night_time(now_struct: time.struct_time | None = None) -> bool:
  """Returns True if nighttime based on local driving time (06:30 ~ 18:30 is Day, 18:30 ~ 06:30 is Night)."""
  if now_struct is None:
    now_struct = time.localtime()
  hour_float = now_struct.tm_hour + now_struct.tm_min / 60.0
  return hour_float < 6.5 or hour_float >= 18.5


class AugmentedRoadView(CameraView):
  def __init__(self, stream_type: VisionStreamType = VisionStreamType.VISION_STREAM_ROAD):
    super().__init__("camerad", stream_type)
    self._set_placeholder_color(BORDER_COLORS[UIStatus.DISENGAGED])

    self.device_camera: DeviceCameraConfig | None = None
    self.view_from_calib = view_frame_from_device_frame.copy()
    self.view_from_wide_calib = view_frame_from_device_frame.copy()

    self._matrix_cache_key = (0, 0.0, 0.0, stream_type)
    self._cached_matrix: np.ndarray | None = None
    self._content_rect = rl.Rectangle()
    self._suppress_camera_for_cluster = False

    self.model_renderer = ModelRenderer()
    self._render_diagnostics = RenderDiagnostics('ui')
    self._hud_renderer = HudRenderer()
    self._overlay_state = OverlayState()
    self.model_renderer._overlay_state = self._overlay_state
    self._hud_renderer._overlay_state = self._overlay_state
    self.alert_renderer = AlertRenderer()
    self.driver_state_renderer = DriverPreview()
    self._view_3d_button = View3dButton()
    self._vr_cam_button = VrCameraPresetButton()
    self._fsd_button = self._view_3d_button

    # debug
    self._pm = messaging.PubMaster(['uiDebug'])
    # uiDebug.plotMode용 ShowPlotMode 캐시 — 파일 읽기라 매 프레임 금지, ~2초 스로틀
    self._plot_mode = 0
    self._plot_mode_next_t = 0.0
    self._border_params = TimedSnapshotCache(
      BorderParamSnapshot(),
      lambda: read_border_params(ui_state.params, ui_state.params_memory),
    )

    self._drive_report_tracker = DriveReportTracker()
    self._drive_report_store = DriveReportStore()
    self._drive_report_mini_hud = DriveReportMiniHud()
    self._drive_report_dialog: DriveReportDialog | None = None
    self._last_drive_report_car_frame: int = -1
    self._model_health_store = ModelHealthStore(base_dir=self._drive_report_store.base_dir)
    self._model_health_tracker = ModelHealthTracker(store=self._model_health_store)
    self._last_model_health_frame: int = -1
    self._last_model_health_save_t: float = 0.0
    self._long_mode_button_rect = rl.Rectangle(0, 0, 0, 0)
    self._long_mode_switching_until: float = 0.0
    self._long_mode_alert_open: bool = False
    self._long_mode_logo_textures: dict[int, object] = {}
    if hasattr(ui_state, "add_offroad_transition_callback"):
      ui_state.add_offroad_transition_callback(self._on_drive_report_offroad)

  def _refresh_plot_mode(self, now: float) -> None:
    if now < self._plot_mode_next_t:
      return
    self._plot_mode_next_t = now + 2.0
    try:
      self._plot_mode = min(max(ui_state.params.get_int("ShowPlotMode"), 0), 255)
    except Exception:
      self._plot_mode = 0

  def set_cluster_hud_connected(self, connected: bool, show_camera: bool = False) -> None:
    self._suppress_camera_for_cluster = connected and not show_camera

  def _render(self, rect):
    # plotMode 갱신(가끔 파일 읽기)은 drawTime 창 밖에서 — total을 오염시키지 않는다
    self._refresh_plot_mode(time.monotonic())
    self._update_drive_report()
    self._update_model_health()
    # Only render when system is started to avoid invalid data access
    start_draw = time.monotonic()
    if not ui_state.started:
      return
    timing = self._render_diagnostics
    timing.start()
    # Preserve uiDebug wall timers and draw order; runtimeTiming also measures
    # thread CPU work so scheduler/GPU waits are not mistaken for render work.
    # scissor begin/end는 raylib 배치 flush 지점이라 특정 구간에 귀속시키지 않는다 —
    # total과 구간 합의 차이(미귀속)로 남는다. extras = carrot 테두리(+텍스트)
    cam_ms = model_ms = ds_ms = hud_ms = alert_ms = extras_ms = 0.0

    if not self._suppress_camera_for_cluster:
      self._switch_stream_if_needed(ui_state.sm)
      self._update_calibration()

    # Create inner content area with border padding
    self._content_rect = rl.Rectangle(
      rect.x + UI_BORDER_SIZE,
      rect.y + UI_BORDER_SIZE,
      rect.width - 2 * UI_BORDER_SIZE,
      rect.height - 2 * UI_BORDER_SIZE,
    )

    # Enable scissor mode to clip all rendering within content rectangle boundaries
    # This creates a rendering viewport that prevents graphics from drawing outside the border
    rl.begin_scissor_mode(
      int(self._content_rect.x),
      int(self._content_rect.y),
      int(self._content_rect.width),
      int(self._content_rect.height)
    )

    _t = time.monotonic()
    is_night = self.is_view_3d_night_mode()
    view_mode = getattr(self._view_3d_button, 'view_mode', 1 if self._view_3d_button.view_3d_mode else 0)
    is_view_3d = self._view_3d_button.view_3d_mode
    is_vr = view_mode == VIEW_MODE_VR
    is_virtual = is_view_3d or is_vr
    vr_cam_btn = getattr(self, "_vr_cam_button", None)
    vr_bird_mode = bool(is_vr and vr_cam_btn is not None and vr_cam_btn.bird_mode)
    if self._suppress_camera_for_cluster:
      rl.draw_rectangle_rec(self._content_rect, rl.BLACK)
    elif is_vr:
      vr_scene = getattr(self.model_renderer, '_view_vr_scene', None)
      vr_horizon = (float(vr_scene.horizon_frac) if vr_scene is not None
                    else (VR_BIRD_POSE.horizon_frac if vr_bird_mode else VR_CHASE_POSE.horizon_frac))
      draw_vr_background(self._content_rect, is_night, horizon_frac=vr_horizon)
    elif is_view_3d:
      self._render_3d_view_background(self._content_rect, is_night)
    else:
      # Render the base camera view
      timing.call('camera', super()._render, rect)
    cam_ms = (time.monotonic() - _t) * 1000.0

    self._overlay_state.update(ui_state, self.client, self.stream_type, self._suppress_camera_for_cluster)

    if not self._suppress_camera_for_cluster:
      # Draw the model overlay only with the camera view
      self.model_renderer.set_view_mode(view_mode, is_night, vr_bird_mode=vr_bird_mode)
      _t = time.monotonic()
      timing.call('model', self.model_renderer.render, self._content_rect)
      model_ms = (time.monotonic() - _t) * 1000.0
    self._hud_renderer.set_view_3d_theme(is_virtual, is_night)
    _t = time.monotonic()
    timing.call('hud', self._hud_renderer.render, self._content_rect)  # includes plot when enabled
    hud_ms = (time.monotonic() - _t) * 1000.0
    _t = time.monotonic()
    timing.call('alert', self.alert_renderer.render, self._content_rect)
    alert_ms = (time.monotonic() - _t) * 1000.0
    _t = time.monotonic()
    timing.call('driver_state', self.driver_state_renderer.draw_onroad, self._content_rect,
                self.alert_renderer.get_alert(ui_state.sm) is not None)
    ds_ms = (time.monotonic() - _t) * 1000.0

    # Custom UI extension point - add custom overlays here
    # Use self._content_rect for positioning within camera bounds
    btn_w = 210
    btn_h = 114
    btn_x = self._content_rect.x + self._content_rect.width - btn_w - 30
    btn_y = max(
      self._content_rect.y + 245,
      self._content_rect.y + (self._content_rect.height - btn_h) / 2 - btn_h - 24,
    )
    self._view_3d_button.render(rl.Rectangle(btn_x, btn_y, btn_w, btn_h))
    if vr_cam_btn is not None:
      if is_vr:
        vr_cam_btn.render(rl.Rectangle(btn_x, btn_y - 68, btn_w, 56))
      else:
        vr_cam_btn.set_rect(rl.Rectangle(0, 0, 0, 0))

    mini_hud = getattr(self, "_drive_report_mini_hud", None)
    tracker = getattr(self, "_drive_report_tracker", None)
    if mini_hud is not None and tracker is not None and getattr(self, "_drive_report_dialog", None) is None:
      mini_hud.render(self._content_rect, tracker.get_live_stats())

    # End clipping region
    rl.end_scissor_mode()

    # Draw colored border based on driving state
    _t = time.monotonic()
    timing.call('border', self._draw_border_carrot, rect)
    extras_ms = (time.monotonic() - _t) * 1000.0

    # publish uiDebug
    msg = messaging.new_message('uiDebug', valid=True)
    ud = msg.uiDebug
    ud.drawTimeMillis = (time.monotonic() - start_draw) * 1000
    ud.cameraTimeMillis = cam_ms
    ud.modelTimeMillis = model_ms
    ud.driverStateTimeMillis = ds_ms
    ud.hudTimeMillis = hud_ms
    ud.alertTimeMillis = alert_ms
    ud.extrasTimeMillis = extras_ms
    ud.plotMode = self._plot_mode
    ud.recording = gui_app.is_recording()
    self._pm.send('uiDebug', msg)
    timing.finish()

  def _handle_mouse_press(self, mouse_pos):
    mode_rect = getattr(self, "_long_mode_button_rect", None)
    if mode_rect is not None and mode_rect.width > 0 and rl.check_collision_point_rec(mouse_pos, mode_rect):
      return
    mini_hud = getattr(self, "_drive_report_mini_hud", None)
    mini_rect = getattr(mini_hud, "rect", None) if mini_hud is not None else None
    if mini_rect is not None and mini_rect.width > 0 and rl.check_collision_point_rec(mouse_pos, mini_rect):
      return
    btn = self._view_3d_button
    vr_btn = getattr(self, "_vr_cam_button", None)
    if btn.is_pressed or rl.check_collision_point_rec(mouse_pos, btn.rect):
      return
    if vr_btn is not None and vr_btn.rect.width > 0 and (vr_btn.is_pressed or rl.check_collision_point_rec(mouse_pos, vr_btn.rect)):
      return
    for ev in gui_app.mouse_events:
      if ev.left_pressed and (
        rl.check_collision_point_rec(ev.pos, btn.rect)
        or (vr_btn is not None and vr_btn.rect.width > 0 and rl.check_collision_point_rec(ev.pos, vr_btn.rect))
      ):
        return
    if not self._hud_renderer.user_interacting() and self._click_callback is not None:
      self._click_callback()

  def _open_drive_report_history(self, initial_history: bool = True) -> None:
    if getattr(self, "_drive_report_dialog", None) is not None:
      return
    dialog: DriveReportDialog | None = None

    def _on_dialog_close() -> None:
      if self._drive_report_dialog is dialog:
        self._drive_report_dialog = None

    dialog = DriveReportDialog(
      None,
      on_close=_on_dialog_close,
      store=self._drive_report_store,
      model_health_store=getattr(self, "_model_health_store", None),
      initial_history=initial_history,
    )
    self._drive_report_dialog = dialog
    gui_app.push_widget(dialog)

  def _flush_model_health(self, force: bool = False) -> dict | None:
    tracker = getattr(self, "_model_health_tracker", None)
    store = getattr(self, "_model_health_store", None)
    if tracker is None:
      return None
    if not force and tracker.frames_total <= 0:
      return None
    snap = tracker.snapshot(time.time())
    if store is not None and tracker.frames_total > 0:
      store.save_health(snap)
      self._last_model_health_save_t = time.monotonic()
    return snap

  def _save_drive_report(self, report: dict, show_dialog: bool) -> None:
    payload = dict(report)
    if "model_health" not in payload:
      snap = self._flush_model_health(force=True)
      if snap is not None:
        payload["model_health"] = snap
    saved = self._drive_report_store.save_report(payload)
    if show_dialog:
      dialog: DriveReportDialog | None = None

      def _on_dialog_close() -> None:
        if self._drive_report_dialog is dialog:
          self._drive_report_dialog = None

      dialog = DriveReportDialog(
        saved,
        on_close=_on_dialog_close,
        store=self._drive_report_store,
        model_health_store=getattr(self, "_model_health_store", None),
      )
      self._drive_report_dialog = dialog
      gui_app.push_widget(dialog)

  def _on_drive_report_offroad(self) -> None:
    if ui_state.started:
      return
    try:
      self._flush_model_health(force=False)
    except Exception:
      pass
    try:
      report = self._drive_report_tracker.finalize_if_eligible(time.time())
      if report is not None:
        self._save_drive_report(report, show_dialog=False)
    except Exception:
      pass

  def _update_model_health(self) -> None:
    try:
      tracker = getattr(self, "_model_health_tracker", None)
      if tracker is None or not ui_state.started:
        return
      sm = ui_state.sm
      if sm is None or not isinstance(sm, dict) and not hasattr(sm, "recv_frame"):
        return
      recv_frame = getattr(sm, "recv_frame", None)
      if not isinstance(recv_frame, dict):
        return
      valid_map = getattr(sm, "valid", None)
      updated_map = getattr(sm, "updated", None)
      seen_map = getattr(sm, "seen", None)

      has_model = (isinstance(seen_map, dict) and seen_map.get("modelV2", False)) or (
        isinstance(valid_map, dict) and valid_map.get("modelV2", False)
      ) or ("modelV2" in recv_frame and int(recv_frame.get("modelV2", -1)) >= 0)
      if not has_model:
        return

      model_frame = int(recv_frame.get("modelV2", -1))
      is_updated = isinstance(updated_map, dict) and bool(updated_map.get("modelV2", False))
      last_frame = getattr(self, "_last_model_health_frame", -1)
      if model_frame == last_frame and not is_updated:
        return
      self._last_model_health_frame = model_frame

      model_v2 = sm["modelV2"]
      model_valid = bool(valid_map.get("modelV2", False)) if isinstance(valid_map, dict) else True

      odom = None
      odom_valid = None
      if (isinstance(seen_map, dict) and seen_map.get("cameraOdometry", False)) or (
        isinstance(valid_map, dict) and "cameraOdometry" in valid_map
      ):
        try:
          odom = sm["cameraOdometry"]
          odom_valid = bool(valid_map.get("cameraOdometry", False)) if isinstance(valid_map, dict) else True
        except Exception:
          odom = None

      pose = None
      pose_valid = None
      if (isinstance(seen_map, dict) and seen_map.get("livePose", False)) or (
        isinstance(valid_map, dict) and "livePose" in valid_map
      ):
        try:
          pose = sm["livePose"]
          pose_valid = bool(valid_map.get("livePose", False)) if isinstance(valid_map, dict) else True
        except Exception:
          pose = None

      gear = "unknown"
      if isinstance(valid_map, dict) and valid_map.get("carState", False):
        try:
          gear = getattr(sm["carState"], "gearShifter", "unknown")
        except Exception:
          gear = "unknown"

      now_mono = time.monotonic()
      snap = tracker.update(
        now_mono,
        model_v2,
        model_valid=model_valid,
        camera_odometry=odom,
        odom_valid=odom_valid,
        live_pose=pose,
        pose_valid=pose_valid,
        gear=gear,
        wall_t=time.time(),
      )
      store = getattr(self, "_model_health_store", None)
      last_save_t = float(getattr(self, "_last_model_health_save_t", 0.0) or 0.0)
      if store is not None and (last_save_t <= 0.0 or (now_mono - last_save_t) >= 2.0):
        store.save_health(snap)
        self._last_model_health_save_t = now_mono
    except Exception:
      pass

  def _get_top_center_model_label(self) -> str:
    """Return active driving model + longitudinal mode label from cached runtime (zero per-frame I/O)."""
    rt: dict = {}
    tracker = getattr(self, "_model_health_tracker", None)
    if tracker is not None:
      try:
        rt = tracker._load_runtime_cached(time.monotonic()) or {}
      except Exception:
        rt = {}
    model_name = str(rt.get("model_name") or "").strip()
    if not model_name:
      try:
        from openpilot.common import big_model_catalog
        model_name = str(big_model_catalog.INTERNAL.get(big_model_catalog.internal_id(), "") or "").strip()
      except Exception:
        model_name = ""
    if not model_name:
      return ""
    long_mode = int(rt.get("longitudinal_mode") or 0)
    long_tag = "OP1.0" if long_mode == 1 else "Carrot"
    return f"{model_name} · {long_tag}"

  def _get_top_center_longitudinal_mode(self) -> int:
    rt: dict = {}
    tracker = getattr(self, "_model_health_tracker", None)
    if tracker is not None:
      try:
        rt = tracker._load_runtime_cached(time.monotonic()) or {}
      except Exception:
        rt = {}
    if "longitudinal_mode" in rt and rt.get("longitudinal_mode") is not None:
      try:
        return LONGITUDINAL_MODE_STOCK_10 if int(rt["longitudinal_mode"]) == LONGITUDINAL_MODE_STOCK_10 else LONGITUDINAL_MODE_CARROT
      except (TypeError, ValueError):
        pass
    return read_longitudinal_mode(getattr(ui_state, "params", None))

  def _get_longitudinal_mode_logo_texture(self, long_mode: int):
    cache = getattr(self, "_long_mode_logo_textures", None)
    if cache is None:
      cache = {}
      self._long_mode_logo_textures = cache
    key = LONGITUDINAL_MODE_STOCK_10 if int(long_mode) == LONGITUDINAL_MODE_STOCK_10 else LONGITUDINAL_MODE_CARROT
    if key in cache:
      return cache[key]
    tex_fn = getattr(gui_app, "texture", None)
    if not callable(tex_fn):
      return None
    rel_path = (
      "icons_mici/settings/comma_icon.png"
      if key == LONGITUDINAL_MODE_STOCK_10
      else "icons/carrot_web.png"
    )
    try:
      tex = tex_fn(rel_path)
    except Exception:
      tex = None
    cache[key] = tex
    return tex

  def _draw_top_center_mode_button(
    self,
    x: float,
    y: float,
    w: float,
    model_badge: str,
    raw_top: str,
    font_size: float,
  ) -> None:
    if not model_badge:
      self._long_mode_button_rect = rl.Rectangle(0, 0, 0, 0)
      if raw_top:
        draw_text_ui_style(raw_top, x + w / 2.0, y + 2.0, font_size, rl.WHITE,
                           align="center_top", y_offset=0.0)
      return

    long_mode = self._get_top_center_longitudinal_mode()
    switching = time.monotonic() < float(getattr(self, "_long_mode_switching_until", 0.0) or 0.0)
    if switching:
      base_name = model_badge.split(" · ")[0]
      label = f"{base_name} · 전환 중..."
      fill = rl.Color(*HMI.with_alpha(HMI.SURFACE_RAISED, 238))
      border = rl.Color(*HMI.AMBER_500)
    elif long_mode == LONGITUDINAL_MODE_STOCK_10:
      label = model_badge
      fill = rl.Color(*HMI.with_alpha(HMI.CHARCOAL_900, 235))
      border = rl.Color(*HMI.SAGE_500)
    else:
      label = model_badge
      fill = rl.Color(*HMI.with_alpha(HMI.CHARCOAL_900, 235))
      border = rl.Color(*HMI.EMBER_500)

    try:
      text_w = float(measure_text_cached(gui_app.font(FontWeight.BOLD), label, font_size).x)
    except Exception:
      text_w = len(label) * font_size * 0.56

    pad_x = 24.0
    pill_h = 46.0
    pill_w = max(220.0, text_w + pad_x * 2.0)
    pill_x = x + (w - pill_w) / 2.0
    pill_y = y + 2.0
    pill_rect = rl.Rectangle(pill_x, pill_y, pill_w, pill_h)

    rl.draw_rectangle_rounded(pill_rect, 0.28, 8, fill)
    rl.draw_rectangle_rounded_lines_ex(pill_rect, 0.28, 8, 2.5, border)
    draw_text_ui_style(
      label,
      pill_x + pill_w / 2.0,
      pill_y + (pill_h - font_size) / 2.0 - 1.0,
      font_size,
      rl.Color(*HMI.IVORY_50),
      align="center_top",
      y_offset=0.0,
    )

    logo_d = 112.0
    logo_x = x + (w - logo_d) / 2.0
    logo_y = pill_y + pill_h + 10.0
    logo_rect = rl.Rectangle(logo_x, logo_y, logo_d, logo_d)
    rl.draw_rectangle_rounded(logo_rect, 1.0, 20, fill)
    rl.draw_rectangle_rounded_lines_ex(logo_rect, 1.0, 20, 3.0, border)

    tex = self._get_longitudinal_mode_logo_texture(long_mode)
    if tex is not None and getattr(tex, "width", 0) > 0 and getattr(tex, "height", 0) > 0:
      fit_h = 72.0 if long_mode == LONGITUDINAL_MODE_STOCK_10 else 76.0
      draw_w = min(logo_d - 20.0, fit_h * float(tex.width) / float(tex.height))
      draw_h = draw_w * float(tex.height) / float(tex.width)
      if switching:
        tint = rl.Color(*HMI.with_alpha(HMI.AMBER_500, 210))
      elif long_mode == LONGITUDINAL_MODE_STOCK_10:
        tint = rl.Color(*HMI.IVORY_50)
      else:
        tint = rl.Color(*HMI.EMBER_450)
      rl.draw_texture_pro(
        tex,
        rl.Rectangle(0.0, 0.0, float(tex.width), float(tex.height)),
        rl.Rectangle(
          logo_x + (logo_d - draw_w) / 2.0,
          logo_y + (logo_d - draw_h) / 2.0,
          draw_w,
          draw_h,
        ),
        rl.Vector2(0.0, 0.0),
        0.0,
        tint,
      )

    self._long_mode_button_rect = rl.Rectangle(
      pill_x - 16.0,
      pill_y - 4.0,
      pill_w + 32.0,
      (logo_y + logo_d) - pill_y + 14.0,
    )
    if raw_top:
      draw_text_ui_style(
        raw_top,
        x + w / 2.0,
        logo_y + logo_d + 6.0,
        font_size * 0.85,
        rl.WHITE,
        align="center_top",
        y_offset=0.0,
      )

  def _handle_longitudinal_mode_button_click(self) -> None:
    sm = getattr(ui_state, "sm", None)
    started = bool(getattr(ui_state, "started", False))
    engaged = bool(getattr(ui_state, "engaged", False))
    car_valid = sm is not None and bool(sm.valid.get("carState", False))
    if started and not car_valid:
      allowed, reason = False, "차량 상태를 확인 중입니다. 기어 P(주차) 완전 정차 후 다시 시도해 주세요."
    else:
      gear = getattr(sm["carState"], "gearShifter", "unknown") if car_valid else "unknown"
      v_ego = float(getattr(sm["carState"], "vEgo", float("nan"))) if car_valid else 0.0
      allowed, reason = can_switch_longitudinal_mode(
        started=started,
        engaged=engaged,
        gear=gear,
        v_ego=v_ego,
      )

    if not allowed:
      if not getattr(self, "_long_mode_alert_open", False):
        dlg = alert_dialog(
          reason or "안전을 위해 기어 P(주차) 완전 정차 상태에서 실행해 주세요.",
          button_text=tr("확인"),
        )
        dlg._callback = lambda _res: setattr(self, "_long_mode_alert_open", False)
        self._long_mode_alert_open = True
        gui_app.push_widget(dlg)
      return

    if time.monotonic() < float(getattr(self, "_long_mode_switching_until", 0.0) or 0.0):
      return
    params = getattr(ui_state, "params", None)
    if params is None:
      return
    current_mode = read_longitudinal_mode(params)
    next_mode = LONGITUDINAL_MODE_CARROT if current_mode == LONGITUDINAL_MODE_STOCK_10 else LONGITUDINAL_MODE_STOCK_10
    params.put_int(LONGITUDINAL_MODE_PARAM, next_mode)
    self._long_mode_switching_until = time.monotonic() + 3.0
    if started:
      params.put_bool("OnroadCycleRequested", True)

  def _update_drive_report(self) -> None:
    try:
      if not ui_state.started:
        return
      sm = ui_state.sm
      if sm is None or not sm.valid.get("carState", False):
        return
      car_frame = int(sm.recv_frame.get("carState", -1))
      if car_frame == self._last_drive_report_car_frame and not sm.updated.get("carState", False):
        return
      self._last_drive_report_car_frame = car_frame

      if getattr(ui_state, "CP", None) is not None and not self._drive_report_tracker.vehicle_name:
        fp = str(getattr(ui_state.CP, "carFingerprint", "") or "").replace("_", " ").strip()
        if fp:
          self._drive_report_tracker.set_vehicle_name(fp)

      car_state = sm["carState"]
      car_control = sm["carControl"] if sm.valid.get("carControl", False) else None
      selfdrive_state = sm["selfdriveState"] if sm.valid.get("selfdriveState", False) else None
      controls_state = sm["controlsState"] if sm.valid.get("controlsState", False) else None
      longitudinal_plan = sm["longitudinalPlan"] if sm.valid.get("longitudinalPlan", False) else None
      radar_state = sm["radarState"] if sm.valid.get("radarState", False) else None
      live_parameters = sm["liveParameters"] if sm.valid.get("liveParameters", False) else None

      report = self._drive_report_tracker.update(
        time.monotonic(),
        car_state,
        car_control=car_control,
        selfdrive_state=selfdrive_state,
        controls_state=controls_state,
        wall_t=time.time(),
        longitudinal_plan=longitudinal_plan,
        radar_state=radar_state,
        live_parameters=live_parameters,
      )
      if report is not None:
        self._save_drive_report(report, show_dialog=True)
    except Exception:
      pass

  def close(self):
    try:
      self._flush_model_health(force=False)
    except Exception:
      pass
    if getattr(self, "_drive_report_dialog", None) is not None:
      self._drive_report_dialog.close_dialog()
      self._drive_report_dialog = None
    if getattr(self, "_drive_report_tracker", None) is not None:
      try:
        report = self._drive_report_tracker.finalize_if_eligible(time.time())
        if report is not None:
          self._save_drive_report(report, show_dialog=False)
      except Exception:
        pass
    if mr := getattr(self, "model_renderer", None):
      mr._overlay.close()
    if hr := getattr(self, "_hud_renderer", None):
      hr._overlay.close()
    if preview := getattr(self, 'driver_state_renderer', None):
      preview.close()
    super().close()

  def _handle_mouse_release(self, mouse_pos):
    mode_rect = getattr(self, "_long_mode_button_rect", None)
    if mode_rect is not None and mode_rect.width > 0 and rl.check_collision_point_rec(mouse_pos, mode_rect):
      self._handle_longitudinal_mode_button_click()
      return
    mini_hud = getattr(self, "_drive_report_mini_hud", None)
    mini_rect = getattr(mini_hud, "rect", None) if mini_hud is not None else None
    if mini_rect is not None and mini_rect.width > 0 and rl.check_collision_point_rec(mouse_pos, mini_rect):
      try:
        sm = ui_state.sm
        if sm is not None and sm.valid.get("carState", False):
          gear = normalize_gear_shifter(getattr(sm["carState"], "gearShifter", None))
          if gear == "park":
            self._open_drive_report_history(initial_history=True)
      except Exception:
        pass
      return
    btn = self._view_3d_button
    if btn.is_pressed or rl.check_collision_point_rec(mouse_pos, btn.rect):
      return

  def _draw_border(self, rect: rl.Rectangle):
    rl.draw_rectangle_lines_ex(rect, UI_BORDER_SIZE, rl.BLACK)
    border_roundness = 0.12
    border_color = BORDER_COLORS.get(ui_state.status, BORDER_COLORS[UIStatus.DISENGAGED])
    border_rect = rl.Rectangle(rect.x + UI_BORDER_SIZE, rect.y + UI_BORDER_SIZE,
                               rect.width - 2 * UI_BORDER_SIZE, rect.height - 2 * UI_BORDER_SIZE)
    rl.draw_rectangle_rounded_lines_ex(border_rect, border_roundness, 10, UI_BORDER_SIZE, border_color)

  def _switch_stream_if_needed(self, sm):
    if sm['selfdriveState'].experimentalMode and WIDE_CAM in self.available_streams:
      v_ego = sm['carState'].vEgo
      if v_ego < WIDE_CAM_MAX_SPEED:
        target = WIDE_CAM
      elif v_ego > ROAD_CAM_MIN_SPEED:
        target = ROAD_CAM
      else:
        # Hysteresis zone - keep current stream
        target = self.stream_type
    else:
      target = ROAD_CAM

    if self.stream_type != target:
      self.switch_stream(target)

  def _update_calibration(self):
    # Update device camera if not already set
    sm = ui_state.sm
    if not self.device_camera and sm.seen['roadCameraState'] and sm.seen['deviceState']:
      self.device_camera = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['roadCameraState'].sensor))]

    # Check if live calibration data is available and valid
    if not (sm.updated["liveCalibration"] and sm.valid['liveCalibration']):
      return

    calib = sm['liveCalibration']
    if len(calib.rpyCalib) != 3 or calib.calStatus != CALIBRATED:
      return

    # Update view_from_calib matrix
    device_from_calib = rot_from_euler(calib.rpyCalib)
    self.view_from_calib = view_frame_from_device_frame @ device_from_calib

    # Update wide calibration if available
    if hasattr(calib, 'wideFromDeviceEuler') and len(calib.wideFromDeviceEuler) == 3:
      wide_from_device = rot_from_euler(calib.wideFromDeviceEuler)
      self.view_from_wide_calib = view_frame_from_device_frame @ wide_from_device @ device_from_calib

  def _calc_frame_matrix(self, rect: rl.Rectangle) -> np.ndarray:
    # Check if we can use cached matrix
    cache_key = (
      ui_state.sm.recv_frame['liveCalibration'],
      self._content_rect.width,
      self._content_rect.height,
      self.stream_type
    )
    if cache_key == self._matrix_cache_key and self._cached_matrix is not None:
      return self._cached_matrix

    # Get camera configuration
    device_camera = self.device_camera or DEFAULT_DEVICE_CAMERA
    is_wide_camera = self.stream_type == WIDE_CAM
    intrinsic = device_camera.ecam.intrinsics if is_wide_camera else device_camera.fcam.intrinsics
    calibration = self.view_from_wide_calib if is_wide_camera else self.view_from_calib
    zoom = 2.0 if is_wide_camera else 1.1

    # Calculate transforms for vanishing point
    calib_transform = intrinsic @ calibration
    kep = calib_transform @ INF_POINT

    # Calculate center points and dimensions
    x, y = self._content_rect.x, self._content_rect.y
    w, h = self._content_rect.width, self._content_rect.height
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    # Calculate max allowed offsets with margins
    margin = 5
    max_x_offset = cx * zoom - w / 2 - margin
    max_y_offset = cy * zoom - h / 2 - margin

    # Calculate and clamp offsets to prevent out-of-bounds issues
    try:
      if abs(kep[2]) > 1e-6:
        x_offset = np.clip((kep[0] / kep[2] - cx) * zoom, -max_x_offset, max_x_offset)
        y_offset = np.clip((kep[1] / kep[2] - cy) * zoom, -max_y_offset, max_y_offset)
      else:
        x_offset, y_offset = 0, 0
    except (ZeroDivisionError, OverflowError):
      x_offset, y_offset = 0, 0

    # Cache the computed transformation matrix to avoid recalculations
    self._matrix_cache_key = cache_key
    self._cached_matrix = np.array([
      [zoom * 2 * cx / w, 0, -x_offset / w * 2],
      [0, zoom * 2 * cy / h, -y_offset / h * 2],
      [0, 0, 1.0]
    ])

    video_transform = np.array([
      [zoom, 0.0, (w / 2 + x - x_offset) - (cx * zoom)],
      [0.0, zoom, (h / 2 + y - y_offset) - (cy * zoom)],
      [0.0, 0.0, 1.0]
    ])
    self.model_renderer.set_transform(video_transform @ calib_transform)

    return self._cached_matrix

  def is_view_3d_night_mode(self) -> bool:
    try:
      theme_mode = self._params.get_int("View3dThemeMode")
      if theme_mode == 0:
        theme_mode = self._params.get_int("FsdThemeMode")
      if theme_mode == 1:
        return True
      elif theme_mode == 2:
        return False
    except Exception:
      pass
    return is_night_time()

  is_fsd_night_mode = is_view_3d_night_mode

  def _get_border_color(self, status: UIStatus) -> rl.Color:
    return BORDER_COLORS.get(status, BORDER_COLORS[UIStatus.DISENGAGED])

  def _render_3d_view_background(self, rect: rl.Rectangle, is_night: bool = True) -> None:
    horizon_y = None
    if hasattr(self.model_renderer, '_car_space_transform') and self.model_renderer._car_space_transform is not None:
      try:
        inf_pt = self.model_renderer._car_space_transform @ np.array([1000.0, 0.0, 0.0])
        if abs(inf_pt[2]) > 1e-4:
          horizon_y = float(inf_pt[1] / inf_pt[2])
      except Exception:
        pass
    if horizon_y is None or not np.isfinite(horizon_y) or horizon_y <= 0:
      horizon_y = getattr(getattr(self.model_renderer, '_view_3d_scene', None), 'horizon_y', None)
    if horizon_y is None or not np.isfinite(horizon_y) or horizon_y <= 0:
      road_y = int(rect.y + rect.height * 0.50)
    else:
      road_y = int(np.clip(horizon_y, rect.y + rect.height * 0.35, rect.y + rect.height * 0.65))
    horizon_h = max(1, int(road_y - rect.y))
    road_h = max(1, int(rect.height - horizon_h))

    if is_night:
      # Dark mode (Night: deep dark asphalt and navy horizon)
      rl.draw_rectangle_gradient_v(
        int(rect.x), int(rect.y), int(rect.width), horizon_h,
        rl.Color(12, 16, 22, 255), rl.Color(18, 24, 34, 255),
      )
      rl.draw_rectangle_gradient_v(
        int(rect.x), road_y, int(rect.width), road_h,
        rl.Color(18, 24, 34, 255), rl.Color(24, 32, 44, 255),
      )
      rl.draw_line_ex(
        rl.Vector2(rect.x, road_y),
        rl.Vector2(rect.x + rect.width, road_y),
        1.5,
        rl.Color(42, 52, 70, 160),
      )
    else:
      # Light mode (Day: rich medium slate asphalt road with soft sky horizon for high lane contrast)
      rl.draw_rectangle_gradient_v(
        int(rect.x), int(rect.y), int(rect.width), horizon_h,
        rl.Color(158, 172, 192, 255), rl.Color(138, 152, 172, 255),
      )
      rl.draw_rectangle_gradient_v(
        int(rect.x), road_y, int(rect.width), road_h,
        rl.Color(122, 135, 154, 255), rl.Color(98, 110, 128, 255),
      )
      rl.draw_line_ex(
        rl.Vector2(rect.x, road_y),
        rl.Vector2(rect.x + rect.width, road_y),
        1.5,
        rl.Color(160, 175, 198, 200),
      )

  _render_fsd_background = _render_3d_view_background


  def _draw_border_carrot(self, rect: rl.Rectangle):
    sm = ui_state.sm
    if not sm.alive["carState"]:
      self._draw_border(rect)
      return

    border_params = self._border_params.refresh(time.monotonic())
    car_state = sm["carState"]

    x = float(rect.x)
    y = float(rect.y)
    w = float(rect.width)
    h = float(rect.height)

    mid_y = y + h / 2.0
    center_gap = 200.0
    gap_half = center_gap / 2.0

    thickness = float(UI_BORDER_SIZE)
    roundness = 0.18
    segments = 10

    # ---------- colors ----------
    if car_state.steeringPressed:
      top_color = self._get_border_color(UIStatus.OVERRIDE)
    elif ui_state.lat_active:
      top_color = self._get_border_color(UIStatus.ENGAGED)
    else:
      top_color = self._get_border_color(UIStatus.DISENGAGED)

    bottom_color = self._get_border_color(ui_state.status)

    left_blink = bool(car_state.leftBlinker)
    right_blink = bool(car_state.rightBlinker)

    # ---------- geometry ----------
    top_h = max(0.0, mid_y - gap_half - y)
    bottom_y = mid_y + gap_half
    bottom_h = max(0.0, y + h - bottom_y)

    # blinker box
    blink_w = UI_BORDER_SIZE
    blink_h = center_gap
    blink_y = mid_y - blink_h / 2.0

    left_blink_rect = rl.Rectangle(
      x,
      blink_y,
      blink_w,
      blink_h
    )
    right_blink_rect = rl.Rectangle(
      x + w - blink_w,
      blink_y,
      blink_w,
      blink_h
    )

    # ---------- top inverted U ----------
    # top horizontal
    rl.draw_rectangle(
      int(x),
      int(y),
      int(w),
      int(thickness),
      top_color
    )

    # top left vertical
    rl.draw_rectangle(
      int(x),
      int(y),
      int(thickness),
      int(top_h),
      top_color
    )

    # top right vertical
    rl.draw_rectangle(
      int(x + w - thickness),
      int(y),
      int(thickness),
      int(top_h),
      top_color
    )

    # ---------- bottom U ----------
    # bottom left vertical
    rl.draw_rectangle(
      int(x),
      int(bottom_y),
      int(thickness),
      int(bottom_h),
      bottom_color
    )

    # bottom right vertical
    rl.draw_rectangle(
      int(x + w - thickness),
      int(bottom_y),
      int(thickness),
      int(bottom_h),
      bottom_color
    )

    # bottom horizontal
    rl.draw_rectangle(
      int(x),
      int(y + h - thickness),
      int(w),
      int(thickness),
      bottom_color
    )

    # ---------- blinkers (Sage #42C285 per HMI side-light tokens) ----------
    blinker_on = rl.Color(*HMI.SAGE_500)
    blinker_off = rl.Color(*HMI.CHARCOAL_950)
    rl.draw_rectangle_rounded(
      left_blink_rect,
      roundness,
      segments,
      blinker_on if left_blink else blinker_off
    )
    rl.draw_rectangle_rounded_lines_ex(
      left_blink_rect,
      roundness,
      segments,
      1.0,
      top_color
    )

    rl.draw_rectangle_rounded(
      right_blink_rect,
      roundness,
      segments,
      blinker_on if right_blink else blinker_off
    )
    rl.draw_rectangle_rounded_lines_ex(
      right_blink_rect,
      roundness,
      segments,
      1.0,
      top_color
    )

    # ---------- lightweight inner edge glow strips (top=steer, bottom=cruise, sides=blinker) ----------
    inner_x = int(x + thickness)
    inner_y = int(y + thickness)
    inner_w = max(1, int(w - 2.0 * thickness))
    inner_h = max(1, int(h - 2.0 * thickness))
    if ui_state.lat_active or car_state.steeringPressed:
      g_top = rl.Color(top_color.r, top_color.g, top_color.b, 95)
      rl.draw_rectangle_gradient_v(inner_x, inner_y, inner_w, 10, g_top, rl.BLANK)
    if ui_state.status in (UIStatus.ENGAGED, UIStatus.OVERRIDE):
      g_bot = rl.Color(bottom_color.r, bottom_color.g, bottom_color.b, 95)
      rl.draw_rectangle_gradient_v(inner_x, inner_y + inner_h - 10, inner_w, 10, rl.BLANK, g_bot)
    if left_blink:
      rl.draw_rectangle_gradient_h(inner_x, inner_y, 18, inner_h, rl.Color(*HMI.with_alpha(HMI.SAGE_500, 110)), rl.BLANK)
    if right_blink:
      rl.draw_rectangle_gradient_h(inner_x + inner_w - 18, inner_y, 18, inner_h, rl.BLANK, rl.Color(*HMI.with_alpha(HMI.SAGE_500, 110)))

    # ---------- text ----------
    text_margin = 30.0
    font_size = 30.0
    line_margin = 2.0

    raw_top = str(car_state.logCarrot).strip()
    model_badge = self._get_top_center_model_label()
    top_left = ""
    top_right = ""
    bottom = ""
    bottom_left = ""
    bottom_right = ""

    top_left = border_params.top_left
    try:
      if sm.alive["carParams"] and sm["carParams"].openpilotLongitudinalControl:
        top_left = border_params.top_left_op_long
    except Exception:
      pass

    try:
      top_right_parts = []

      if sm.alive["liveDelay"]:
        live_delay = sm["liveDelay"]
        top_right_parts.append(
          f"LD[{live_delay.calPerc:.0f}%,{live_delay.lateralDelay:.2f}]"
        )

      if sm.alive["liveTorqueParameters"]:
        ltp = sm["liveTorqueParameters"]
        live_valid = "ON" if ltp.liveValid else "OFF"
        top_right_parts.append(
          f"LT[{ltp.calPerc:.0f}%,{live_valid}]({ltp.latAccelFactorFiltered:.2f}/{ltp.frictionCoefficientFiltered:.2f})"
        )

      if sm.alive["liveParameters"]:
        lp = sm["liveParameters"]
        top_right_parts.append(f"SR({lp.steerRatio:.1f},{border_params.custom_sr:.1f})")

      top_right = ", ".join(top_right_parts)
    except Exception:
      print("Error accessing live debug data for top right text")
      top_right = ""

    if sm.alive["lateralPlan"]:
      lat_plan = sm["lateralPlan"]
      bottom = str(lat_plan.latDebugText)

    bottom_left = border_params.bottom_left
    bottom_right = border_params.bottom_right

    # text positions
    ivory_sec = rl.Color(*HMI.IVORY_200)
    top_text_y = y + line_margin
    bottom_text_y = bottom_y + bottom_h - font_size - 2
    self._draw_top_center_mode_button(x, y, w, model_badge, raw_top, font_size)
    draw_text_ui_style(top_left, x + text_margin, top_text_y, font_size, ivory_sec,
                       align="left_top", y_offset=0.0)
    draw_text_ui_style(top_right, x + w - text_margin, top_text_y, font_size, ivory_sec,
                       align="right_top", y_offset=0.0)

    draw_text_ui_style(bottom, x + w / 2.0, bottom_text_y, font_size, ivory_sec,
                       align="center_top", y_offset=0.0)
    draw_text_ui_style(bottom_left, x + text_margin, bottom_text_y, font_size, ivory_sec,
                       align="left_top", y_offset=0.0)
    draw_text_ui_style(bottom_right, x + w - text_margin, bottom_text_y, font_size, ivory_sec,
                       align="right_top", y_offset=0.0)

if __name__ == "__main__":
  gui_app.init_window("OnRoad Camera View")
  road_camera_view = AugmentedRoadView(ROAD_CAM)
  gui_app.push_widget(road_camera_view)
  print("***press space to switch camera view***")
  try:
    for _ in gui_app.render():
      ui_state.update()
      if rl.is_key_released(rl.KeyboardKey.KEY_SPACE):
        if WIDE_CAM in road_camera_view.available_streams:
          stream = ROAD_CAM if road_camera_view.stream_type == WIDE_CAM else WIDE_CAM
          road_camera_view.switch_stream(stream)
  finally:
    road_camera_view.close()
