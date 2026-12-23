import time
import pyray as rl
from openpilot.common.params import Params
from openpilot.selfdrive.ui import hmi_tokens as HMI
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget


VIEW_MODE_AR = 0
VIEW_MODE_3D = 1
VIEW_MODE_VR = 2


class View3dButton(Widget):
  def __init__(self, width: int = 210, height: int = 114):
    super().__init__()
    self._params = Params()
    self._rect = rl.Rectangle(0, 0, width, height)
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_semi_bold = gui_app.font(FontWeight.SEMI_BOLD)
    self._last_read_t = 0.0
    self._view_mode_param_supported = True
    self._view_mode = self._read_initial_mode()
    self._write_param(self._view_mode)

  def _try_get_bool(self, key: str) -> bool | None:
    try:
      return bool(self._params.get_bool(key))
    except Exception:
      return None

  def _try_get_int(self, key: str) -> int | None:
    try:
      return int(self._params.get_int(key))
    except Exception:
      self._view_mode_param_supported = False
      return None

  def _read_initial_mode(self) -> int:
    vm = self._try_get_int("ViewMode")
    if vm is not None and vm in (VIEW_MODE_AR, VIEW_MODE_3D, VIEW_MODE_VR):
      if vm == VIEW_MODE_AR:
        v3d = self._try_get_bool("View3dMode")
        fsd = self._try_get_bool("FsdViewMode")
        if v3d or fsd:
          return VIEW_MODE_3D
      return vm
    v3d = self._try_get_bool("View3dMode")
    if v3d is not None:
      return VIEW_MODE_3D if v3d else VIEW_MODE_AR
    return VIEW_MODE_3D if self._try_get_bool("FsdViewMode") else VIEW_MODE_AR

  def _read_param(self) -> int:
    if self._view_mode_param_supported:
      vm = self._try_get_int("ViewMode")
      if vm is not None and vm in (VIEW_MODE_AR, VIEW_MODE_3D, VIEW_MODE_VR):
        return vm
    # Do not clobber VR mode back to AR when running with un-recompiled Cython params_pyx
    if self._view_mode == VIEW_MODE_VR:
      return VIEW_MODE_VR
    v3d = self._try_get_bool("View3dMode")
    if v3d is not None:
      return VIEW_MODE_3D if v3d else VIEW_MODE_AR
    return VIEW_MODE_3D if self._try_get_bool("FsdViewMode") else VIEW_MODE_AR

  def _write_param(self, val: int) -> None:
    mode = int(val) % 3
    try:
      self._params.put_int("ViewMode", mode)
    except Exception:
      self._view_mode_param_supported = False
    is_3d = mode == VIEW_MODE_3D
    for key in ("FsdViewMode", "View3dMode"):
      try:
        self._params.put_bool(key, is_3d)
      except Exception:
        pass

  def set_rect(self, rect: rl.Rectangle) -> None:
    super().set_rect(rect)
    self._rect = rl.Rectangle(rect.x, rect.y, rect.width, rect.height)

  @property
  def view_mode(self) -> int:
    return self._view_mode

  @property
  def view_3d_mode(self) -> bool:
    return self._view_mode == VIEW_MODE_3D

  @property
  def vr_mode(self) -> bool:
    return self._view_mode == VIEW_MODE_VR

  @property
  def is_virtual_mode(self) -> bool:
    return self._view_mode in (VIEW_MODE_3D, VIEW_MODE_VR)

  @property
  def fsd_mode(self) -> bool:
    return self._view_mode == VIEW_MODE_3D

  def _handle_mouse_release(self, _):
    super()._handle_mouse_release(_)
    self._view_mode = (self._view_mode + 1) % 3
    self._last_read_t = time.monotonic()
    self._write_param(self._view_mode)

  def _render(self, rect: rl.Rectangle) -> None:
    now = time.monotonic()
    if now - self._last_read_t > 1.0:
      self._last_read_t = now
      self._view_mode = self._read_param()

    draw_rect = rect if rect is not None else self._rect
    is_compact = draw_rect.width < 120

    if self._view_mode == VIEW_MODE_VR:
      bg_color = rl.Color(*HMI.with_alpha((16, 25, 21, 255), 235)) if not self.is_pressed else rl.Color(24, 38, 32, 245)
      border_color = rl.Color(*HMI.SAGE_500)
      main_text = "AR VIEW" if not is_compact else "AR"
      sub_text = "VR ON" if not is_compact else "VR"
      main_color = rl.Color(*HMI.SAGE_LIGHT_FG)
      sub_color = rl.Color(*HMI.IVORY_200)
    elif self._view_mode == VIEW_MODE_3D:
      bg_color = rl.Color(*HMI.with_alpha((26, 20, 16, 255), 235)) if not self.is_pressed else rl.Color(39, 28, 20, 245)
      border_color = rl.Color(*HMI.EMBER_500)
      main_text = "VR VIEW" if not is_compact else "VR"
      sub_text = "3D ON" if not is_compact else "3D"
      main_color = rl.Color(*HMI.EMBER_LIGHT_FG)
      sub_color = rl.Color(*HMI.IVORY_200)
    else:
      bg_color = rl.Color(*HMI.with_alpha(HMI.CHARCOAL_900, 225)) if not self.is_pressed else rl.Color(*HMI.with_alpha(HMI.SURFACE_RAISED, 245))
      border_color = rl.Color(*HMI.BORDER_DEFAULT)
      main_text = "3D VIEW" if not is_compact else "3D"
      sub_text = "AR ON" if not is_compact else "AR"
      main_color = rl.Color(*HMI.IVORY_50)
      sub_color = rl.Color(*HMI.IVORY_500)

    # Rounded card button
    rl.draw_rectangle_rounded(draw_rect, 0.22, 8, bg_color)
    rl.draw_rectangle_rounded_lines_ex(draw_rect, 0.22, 8, 2.0, border_color)

    if is_compact:
      font_size = 17
      size = measure_text_cached(self._font_bold, main_text, font_size)
      tx = draw_rect.x + (draw_rect.width - size.x) / 2
      ty = draw_rect.y + 4
      rl.draw_text_ex(self._font_bold, main_text, rl.Vector2(tx, ty), font_size, 0, main_color)

      sub_font_size = 12
      sub_size = measure_text_cached(self._font_semi_bold, sub_text, sub_font_size)
      stx = draw_rect.x + (draw_rect.width - sub_size.x) / 2
      sty = draw_rect.y + draw_rect.height - sub_size.y - 4
      rl.draw_text_ex(self._font_semi_bold, sub_text, rl.Vector2(stx, sty), sub_font_size, 0, sub_color)
    else:
      font_size = 38 if len(main_text) > 6 else 44
      size = measure_text_cached(self._font_bold, main_text, font_size)
      tx = draw_rect.x + (draw_rect.width - size.x) / 2
      ty = draw_rect.y + 14
      rl.draw_text_ex(self._font_bold, main_text, rl.Vector2(tx, ty), font_size, 0, main_color)

      sub_font_size = 28
      sub_size = measure_text_cached(self._font_semi_bold, sub_text, sub_font_size)
      stx = draw_rect.x + (draw_rect.width - sub_size.x) / 2
      sty = draw_rect.y + draw_rect.height - sub_size.y - 14
      rl.draw_text_ex(self._font_semi_bold, sub_text, rl.Vector2(stx, sty), sub_font_size, 0, sub_color)


# Backward compatibility alias
FsdButton = View3dButton


class VrCameraPresetButton(Widget):
  """Compact toggle switching VR Mode between Chase View and elevated Bird View."""

  def __init__(self, width: int = 210, height: int = 56):
    super().__init__()
    self._rect = rl.Rectangle(0, 0, width, height)
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._bird_mode = False

  @property
  def bird_mode(self) -> bool:
    return self._bird_mode

  @property
  def preset(self) -> str:
    return 'bird' if self._bird_mode else 'chase'

  def set_rect(self, rect: rl.Rectangle) -> None:
    super().set_rect(rect)
    self._rect = rl.Rectangle(rect.x, rect.y, rect.width, rect.height)

  def _handle_mouse_release(self, _):
    super()._handle_mouse_release(_)
    self._bird_mode = not self._bird_mode

  def _render(self, rect: rl.Rectangle) -> None:
    draw_rect = rect if rect is not None else self._rect
    is_compact = draw_rect.width < 120
    if self._bird_mode:
      bg_color = rl.Color(*HMI.with_alpha(HMI.EMBER_SOFT_BG, 235)) if not self.is_pressed else rl.Color(55, 28, 12, 248)
      border_color = rl.Color(*HMI.EMBER_500)
      label = "BIRD" if is_compact else "BIRD VIEW"
      text_color = rl.Color(*HMI.EMBER_LIGHT_FG)
    else:
      bg_color = rl.Color(*HMI.with_alpha(HMI.CHARCOAL_900, 225)) if not self.is_pressed else rl.Color(*HMI.with_alpha(HMI.SURFACE_RAISED, 245))
      border_color = rl.Color(*HMI.BORDER_STRONG)
      label = "CHASE" if is_compact else "CHASE VIEW"
      text_color = rl.Color(*HMI.IVORY_50)

    rl.draw_rectangle_rounded(draw_rect, 0.28, 8, bg_color)
    rl.draw_rectangle_rounded_lines_ex(draw_rect, 0.28, 8, 2.0, border_color)
    font_size = 12 if is_compact else 24
    sz = measure_text_cached(self._font_bold, label, font_size)
    tx = draw_rect.x + (draw_rect.width - sz.x) * 0.5
    ty = draw_rect.y + (draw_rect.height - sz.y) * 0.5
    rl.draw_text_ex(self._font_bold, label, rl.Vector2(tx, ty), font_size, 0, text_color)

