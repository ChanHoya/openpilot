"""Canonical CarrotPilot HMI design tokens (C3 2160x1080 & C4 536x240).

Matches ``jominki354/CarrotPilot_hmi_design_system`` primitive, semantic, and
component token definitions. Colors are stored as immutable RGBA tuples so this
module has zero runtime dependencies and stays safe under test stubs that
monkeypatch ``pyray``.
"""

from __future__ import annotations

import sys
from typing import Any

RGBA = tuple[int, int, int, int]

# Primitive palette: Charcoal (dark warm neutrals)
CHARCOAL_800: RGBA = (22, 21, 19, 255)    # #161513 sky fallback
CHARCOAL_850: RGBA = (18, 17, 16, 255)    # #121110 sign ink
CHARCOAL_870: RGBA = (13, 12, 11, 255)    # #0D0C0B ground fallback
CHARCOAL_900: RGBA = (16, 15, 14, 255)    # #100F0E surface
CHARCOAL_930: RGBA = (10, 10, 9, 255)     # #0A0A09 traffic-light body
CHARCOAL_950: RGBA = (8, 7, 7, 255)       # #080707 canvas
CHARCOAL_990: RGBA = (5, 5, 4, 255)       # #050504 scrim & outline

# Primitive palette: Ivory (light warm neutrals)
IVORY_50: RGBA = (247, 245, 242, 255)     # #F7F5F2 primary text / lane / lead
IVORY_100: RGBA = (246, 244, 239, 255)    # #F6F4EF sign face
IVORY_200: RGBA = (230, 226, 218, 255)    # #E6E2DA secondary text
IVORY_300: RGBA = (212, 207, 197, 255)    # #D4CFC5 path off
IVORY_400: RGBA = (184, 178, 167, 255)    # #B8B2A7 road edge
IVORY_500: RGBA = (154, 148, 138, 255)    # #9A948A dim / missing value
IVORY_600: RGBA = (111, 106, 98, 255)     # #6F6A62 unavailable lane

# Primitive palette: Ember (Carrot active driving)
EMBER_300: RGBA = (243, 178, 133, 255)    # #F3B285 override / sweep highlight
EMBER_450: RGBA = (245, 138, 69, 255)     # #F58A45 road path active
EMBER_500: RGBA = (240, 130, 62, 255)     # #F0823E engaged accent
EMBER_SOFT_BG: RGBA = (39, 20, 8, 255)    # #271408 soft ember surface
EMBER_LIGHT_FG: RGBA = (255, 167, 124, 255)  # #FFA77C light ember text

# Primitive palette: Semantic status colors
SAGE_500: RGBA = (66, 194, 133, 255)      # #42C285 go / green signal / blinker
SAGE_LIGHT_FG: RGBA = (123, 215, 177, 255)  # #7BD7B1 light sage text
AMBER_500: RGBA = (245, 200, 76, 255)     # #F5C84C caution / yellow lane
CRIMSON_500: RGBA = (240, 56, 78, 255)    # #F0384E danger / alert / brake
CRIMSON_800: RGBA = (163, 33, 30, 255)    # #A3211E speed-limit sign ring
CRIMSON_950: RGBA = (34, 6, 6, 255)       # #220606 critical alarm background

# Warm Graphite & Ember UI surfaces / borders (matching web token ladder)
SURFACE_RAISED: RGBA = (27, 26, 25, 255)  # #1B1A19
SURFACE_ALT: RGBA = (21, 20, 19, 255)     # #151413
BORDER_SUBTLE: RGBA = (40, 39, 38, 255)   # #282726
BORDER_DEFAULT: RGBA = (66, 65, 63, 255)  # #42413F
BORDER_STRONG: RGBA = (115, 113, 110, 255)  # #73716E

# Semantic role aliases
CANVAS: RGBA = CHARCOAL_950
SURFACE: RGBA = CHARCOAL_900
SCRIM: RGBA = CHARCOAL_990
ALARM_BG: RGBA = CRIMSON_950

TEXT_PRIMARY: RGBA = IVORY_50
TEXT_SECONDARY: RGBA = IVORY_200
TEXT_DIM: RGBA = IVORY_500

ENGAGED: RGBA = EMBER_500
OVERRIDE: RGBA = IVORY_50
CAUTION: RGBA = AMBER_500
DANGER: RGBA = CRIMSON_500
GO: RGBA = SAGE_500

ROAD_PATH: RGBA = EMBER_450
ROAD_PATH_OVERRIDE: RGBA = EMBER_300
ROAD_PATH_OFF: RGBA = IVORY_300
ROAD_LANE: RGBA = IVORY_50
ROAD_LANE_YELLOW: RGBA = AMBER_500
ROAD_EDGE: RGBA = IVORY_400
ROAD_LEAD: RGBA = IVORY_50

SIGN_FACE: RGBA = IVORY_100
SIGN_INK: RGBA = CHARCOAL_850
SIGN_RING: RGBA = CRIMSON_800

# Quiet disengaged border (slightly lifted from pure black for framing clarity)
BORDER_DISENGAGED: RGBA = (20, 19, 18, 255)  # #141312
BORDER_OVERRIDE: RGBA = IVORY_500            # #9A948A

# Component thresholds & geometry constants
DEVICE_CPU_LIMIT = 80
DEVICE_MEM_LIMIT = 85
DEVICE_DISK_FREE_LIMIT = 15
DEVICE_VOLT_LIMIT = 11.8

SPEED_LIMIT_OVER_HYSTERESIS = 2

LEAD_CAUTION_DIST = 11.0
LEAD_DANGER_DIST = 6.5
LEAD_CAUTION_TTC = 6.0
LEAD_DANGER_TTC = 3.0

SCRIM_TOP_REACH = 0.34
SCRIM_BOTTOM_REACH = 0.30
SCRIM_STRENGTH = 0.40
SCRIM_STEPS = 6

TPMS_LOW_LIMIT = 31
TPMS_MIN = 5
TPMS_MAX = 60


def with_alpha(rgba: RGBA, alpha: int) -> RGBA:
  """Return a copy of an RGBA tuple with alpha clamped to [0, 255]."""
  return (rgba[0], rgba[1], rgba[2], max(0, min(255, int(alpha))))


def to_color(rgba: RGBA, alpha: int | None = None, rl_mod: Any = None) -> Any:
  """Convert an RGBA tuple to a Raylib Color using the active ``pyray`` module."""
  mod = rl_mod if rl_mod is not None else sys.modules.get("pyray")
  if mod is None:
    import pyray as mod  # type: ignore[no-redef]
  a = rgba[3] if alpha is None else max(0, min(255, int(alpha)))
  return mod.Color(rgba[0], rgba[1], rgba[2], a)
