import math
import numpy as np
from openpilot.cereal import car
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.selfdrive.controls.lib.carrot_cruise import longitudinal_targets
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.common.params import Params
from opendbc.car.hyundai.values import is_ray_pedal_control
from openpilot.selfdrive.controls.lib.cruise_coasting import (
  CruiseCoastingControl, MAX_PLAN_AGE, coasting_relief, no_coasting_lead,
)

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

HYUNDAI_LONGITUDINAL_KP = 1.0
HYUNDAI_LONGITUDINAL_KI = 0.0
HYUNDAI_LONGITUDINAL_KF = 1.0
STOPPING_ACCEL_DEFAULT = -50  # Params use hundredths of m/s^2
STOPPING_ACCEL_MIN = -100
STOPPING_ACCEL_MAX = -50

LongCtrlState = car.CarControl.Actuators.LongControlState


def long_control_state_trans(CP, active, long_control_state, v_ego,
                             should_stop, brake_pressed, cruise_standstill, a_ego, stopping_accel, radarState):
  stopping_condition = should_stop
  stopping_accel = stopping_accel if stopping_accel < 0.0 else -0.5
  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)
  started_condition = v_ego > CP.vEgoStarting

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        if starting_condition and CP.startingState:
          long_control_state = LongCtrlState.starting
        else:
          long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition and CP.startingState:
        long_control_state = LongCtrlState.starting
      elif starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state in [LongCtrlState.starting, LongCtrlState.pid]:
      if stopping_condition:
        leadOne = radarState.leadOne
        fcw_stop = leadOne.status and leadOne.dRel < 4.0
        if a_ego > stopping_accel or fcw_stop:
          long_control_state = LongCtrlState.stopping
        elif long_control_state == LongCtrlState.starting:
          long_control_state = LongCtrlState.stopping
      elif started_condition:
        long_control_state = LongCtrlState.pid
  return long_control_state

class LongControl:
  stock_longitudinal_mode: bool = False

  def __init__(self, CP, stock_longitudinal_mode: bool = False):
    self.CP = CP
    self.stock_longitudinal_mode = bool(stock_longitudinal_mode)
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             k_f=CP.longitudinalTuning.kf, rate=1 / DT_CTRL)
    self.last_output_accel = 0.0
    self.coasting = CruiseCoastingControl()


    self.params = Params()
    self.readParamCount = 0
    self._refresh_stopping_accel()
    self.j_lead = 0.0

    ray_pedal_control = is_ray_pedal_control(CP)
    self.hyundai_fixed_longitudinal_tuning = CP.brand == "hyundai" and not ray_pedal_control
    self._stock_hyundai_low_speed_assist = False
    if self.stock_longitudinal_mode:
      self._apply_stock_10_longitudinal_tuning()
    elif self.hyundai_fixed_longitudinal_tuning:
      self._apply_hyundai_longitudinal_tuning()
    elif ray_pedal_control:
      self._refresh_longitudinal_tuning()
    elif CP.brand == "toyota":
      self._apply_toyota_longitudinal_tuning()

    self.use_accel_pid = bool(self.stock_longitudinal_mode or CP.brand == "toyota")

  def _apply_stock_10_longitudinal_tuning(self):
    # openpilot 1.0 LongControl uses accel error (a_target - a_ego) with kf=1.0.
    # For Hyundai without explicit stock ki, add low-speed accel PID gains that
    # fade cleanly to 0 before highway speeds to overcome torque-converter creep
    # and braking lag without altering >= 45 km/h pure feedforward behavior.
    ki_bp = list(self.CP.longitudinalTuning.kiBP)
    ki_v = list(self.CP.longitudinalTuning.kiV)
    if self.CP.brand == "hyundai" and (not ki_v or max(abs(float(v)) for v in ki_v) < 1e-6):
      self._stock_hyundai_low_speed_assist = True
      self.pid._k_p = ([0.0], [0.0])
      self.pid._k_i = ([0.0, 3.0, 6.0], [0.22, 0.12, 0.0])
    else:
      self._stock_hyundai_low_speed_assist = False
      self.pid._k_p = ([0.0], [0.0])
      self.pid._k_i = (ki_bp, ki_v)
    self.pid.k_f = 1.0
    self.stopping_accel = float(self.CP.stopAccel)

  def _refresh_stopping_accel(self):
    try:
      value = float(self.params.get_float("StoppingAccel"))
    except (TypeError, ValueError):
      value = STOPPING_ACCEL_DEFAULT
    if not math.isfinite(value):
      value = STOPPING_ACCEL_DEFAULT
    # Enforce the menu bounds even for stale Params or direct writes.
    self.stopping_accel = min(STOPPING_ACCEL_MAX, max(STOPPING_ACCEL_MIN, value)) * 0.01

  def _apply_hyundai_longitudinal_tuning(self):
    # Hyundai, Kia, and Genesis all use the opendbc "hyundai" brand. Keep the
    # complete acceleration/deceleration feedforward path intact instead of
    # allowing a stale or unsafe persistent tuning value to override it.
    self.pid._k_p = ([0.0], [HYUNDAI_LONGITUDINAL_KP])
    self.pid._k_i = ([0.0], [HYUNDAI_LONGITUDINAL_KI])
    self.pid.k_f = HYUNDAI_LONGITUDINAL_KF

  def _refresh_longitudinal_tuning(self):
    if self.stock_longitudinal_mode:
      self._apply_stock_10_longitudinal_tuning()
    elif self.hyundai_fixed_longitudinal_tuning:
      self._apply_hyundai_longitudinal_tuning()
    elif self.CP.brand == "toyota":
      self._apply_toyota_longitudinal_tuning()
    elif len(self.CP.longitudinalTuning.kpBP) == 1 and len(self.CP.longitudinalTuning.kiBP) == 1:
      longitudinalTuningKpV = self.params.get_float("LongTuningKpV") * 0.01
      longitudinalTuningKiV = self.params.get_float("LongTuningKiV") * 0.001
      self.pid._k_p = (self.CP.longitudinalTuning.kpBP, [longitudinalTuningKpV])
      self.pid._k_i = (self.CP.longitudinalTuning.kiBP, [longitudinalTuningKiV])
      self.pid.k_f = self.params.get_float("LongTuningKf") * 0.01

  def _apply_toyota_longitudinal_tuning(self):
    # Toyota's CarController closes the acceleration loop at the PCM send rate.
    # Pass the planner target through; a second acceleration PID here feeds
    # measured-acceleration noise and duplicate correction into that loop.
    self.pid._k_p = ([0.0], [0.0])
    self.pid._k_i = ([0.0], [0.0])
    self.pid.k_f = 1.0

  def reset(self):
    self.pid.reset()
    self.coasting.reset()

  def update(self, active, CS, long_plan, accel_limits, t_since_plan, radarState, parallax=None, pitch: float = 0.0):

    soft_hold_active = CS.softHoldActive > 0
    a_target_ff = long_plan.aTarget
    v_target_now = long_plan.vTargetNow
    j_target_now = long_plan.jTargetNow
    a_target_ff, v_target_now, should_stop = longitudinal_targets(parallax, CS.vEgo, a_target_ff, v_target_now, long_plan.shouldStop)

    self.readParamCount += 1
    if self.readParamCount >= 100:
      self.readParamCount = 0
      if not self.stock_longitudinal_mode:
        self._refresh_stopping_accel()
    elif self.readParamCount == 10:
      self._refresh_longitudinal_tuning()


    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    if self.stock_longitudinal_mode:
      starting_condition = not should_stop and not CS.cruiseState.standstill and not CS.brakePressed
      if not active:
        self.long_control_state = LongCtrlState.off
      elif self.long_control_state == LongCtrlState.off:
        self.long_control_state = LongCtrlState.pid if starting_condition else LongCtrlState.stopping
      elif self.long_control_state == LongCtrlState.stopping:
        if starting_condition:
          self.long_control_state = LongCtrlState.pid
      elif self.long_control_state == LongCtrlState.pid:
        if should_stop:
          self.long_control_state = LongCtrlState.stopping
    else:
      self.long_control_state = long_control_state_trans(self.CP, active, self.long_control_state, CS.vEgo,
                                                         should_stop, CS.brakePressed,
                                                         CS.cruiseState.standstill, CS.aEgo, self.stopping_accel, radarState)
    if active and soft_hold_active:
      self.long_control_state = LongCtrlState.stopping

    if self.long_control_state == LongCtrlState.off:
      self.reset()
      output_accel = 0.

    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel

      if soft_hold_active:
        output_accel = self.CP.stopAccel
      elif self.stock_longitudinal_mode:
        v_ego = float(CS.vEgo)
        standstill = bool(getattr(CS, "standstill", False))
        lead_one = getattr(radarState, "leadOne", None) if radarState is not None else None
        d_rel_l = float(getattr(lead_one, "dRel", 999.0)) if (lead_one is not None and bool(getattr(lead_one, "status", False))) else 999.0
        close_bumper = math.isfinite(d_rel_l) and d_rel_l < 2.2
        if output_accel > self.CP.stopAccel:
          output_accel = min(output_accel, 0.0)
          if not standstill and v_ego > 0.25:
            if close_bumper:
              rolling_floor = min(output_accel, -1.25)
              output_accel = max(rolling_floor, output_accel - 0.65 * DT_CTRL)
            else:
              rolling_floor = min(output_accel, -0.85)
              output_accel = max(rolling_floor, output_accel - 0.35 * DT_CTRL)
          else:
            output_accel -= 1.0 * DT_CTRL
      # Restore the original one-way ramp. Do not unwind stronger braking.
      elif output_accel > self.stopping_accel:
        output_accel = min(output_accel, 0.0)
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      self.reset()

    elif self.long_control_state == LongCtrlState.starting:
      output_accel = self.CP.startAccel
      self.reset()

    else:  # LongCtrlState.pid
      target = getattr(long_plan, 'cruiseCoastingTarget', 0.0)
      percent = getattr(long_plan, 'cruiseCoastingPercent', 0)
      relief = 0.0
      if ((not self.stock_longitudinal_mode) and target > 0.0 and percent > 0 and self.CP.openpilotLongitudinalControl and
          0.0 <= t_since_plan <= MAX_PLAN_AGE and
          long_plan.longitudinalPlanSource == 'cruise' and not long_plan.fcw and not should_stop and
          not CS.brakePressed and not CS.gasPressed and not CS.carrotCruise and
          abs(long_plan.cruiseTarget - CS.vCruise) < 0.001 and
          not CS.cruiseState.standstill and no_coasting_lead(radarState) and
          math.isfinite(CS.aEgo) and math.isfinite(a_target_ff) and math.isfinite(v_target_now) and
          accel_limits[1] >= 0.0):
        relief = coasting_relief(CS.vEgo, target, percent)
      if relief == 0.0:
        self.coasting.reset()
      if self.use_accel_pid:
        error = a_target_ff - CS.aEgo
      else:
        error = v_target_now - CS.vEgo
      previous_integral = self.pid.i
      if self.stock_longitudinal_mode and self.use_accel_pid and self._stock_hyundai_low_speed_assist:
        v_ego = float(CS.vEgo)
        standstill = bool(getattr(CS, "standstill", False))
        # Bidirectional anti-windup and speed-ceiling reset so low-speed integral
        # never drags into acceleration or leaks into >= 21.6 km/h cruising.
        if v_ego >= 6.0:
          self.pid.i = 0.0
        elif v_ego > 5.2 and self.pid.i != 0.0:
          self.pid.i *= float(np.clip(np.interp(v_ego, [5.2, 6.0], [1.0, 0.0]), 0.0, 1.0))
        if a_target_ff < -0.10 and self.pid.i > 0.0:
          self.pid.i = 0.0
        elif a_target_ff >= -0.05 and self.pid.i < 0.0:
          self.pid.i = 0.0

        if (standstill or v_ego < 0.45) and a_target_ff >= -0.05:
          # Standstill / wheel-speed deadzone (0..0.8 kph unstick spike): pure FF.
          self.pid.reset()
          output_accel = a_target_ff
        elif a_target_ff >= -0.05:
          # Low-speed acceleration: avoid integral windup across ~0.5..0.7s powertrain lag;
          # compensate 5..38 kph shift deadband and uphill grade with gentle lag-free feedforward.
          self.pid.reset()
          acc_ff = 0.0
          if v_ego < 10.5 and a_target_ff > 0.12:
            v_acc_w = float(np.clip(np.interp(v_ego, [0.45, 1.5, 5.5, 8.5, 10.5], [0.0, 1.0, 0.90, 0.65, 0.0]), 0.0, 1.0))
            a_acc_w = float(np.clip(np.interp(a_target_ff, [0.12, 0.40], [0.0, 1.0]), 0.0, 1.0))
            lead_acc_scale = 1.0
            lead_launch_extra = 0.0
            lead_one = getattr(radarState, "leadOne", None) if radarState is not None else None
            if lead_one is not None and bool(getattr(lead_one, "status", False)):
              d_rel_l = float(getattr(lead_one, "dRel", 999.0))
              v_rel_l = float(getattr(lead_one, "vRel", 0.0))
              a_lead_l = float(getattr(lead_one, "aLeadK", 0.0))
              if math.isfinite(d_rel_l) and math.isfinite(v_rel_l) and math.isfinite(a_lead_l) and d_rel_l < 18.0:
                d_close_w = float(np.clip(np.interp(d_rel_l, [10.0, 18.0], [1.0, 0.0]), 0.0, 1.0))
                al_fade = float(np.clip(np.interp(a_lead_l, [-0.15, 0.25], [0.0, 1.0]), 0.0, 1.0))
                vr_fade = float(np.clip(np.interp(v_rel_l, [-0.20, 0.50], [0.0, 1.0]), 0.0, 1.0))
                lead_ok = max(al_fade, vr_fade) if a_lead_l > -0.25 else 0.0
                lead_acc_scale = 1.0 - d_close_w * (1.0 - lead_ok)
              if (bool(getattr(lead_one, "radar", True)) and v_ego < 3.5
                  and math.isfinite(d_rel_l) and math.isfinite(v_rel_l) and math.isfinite(a_lead_l)
                  and d_rel_l > 3.2 and v_rel_l > 0.50 and a_lead_l > 0.25):
                lead_launch_extra = (
                  0.06
                  * float(np.clip(np.interp(v_ego, [0.45, 1.2, 2.8, 3.5], [0.0, 1.0, 1.0, 0.0]), 0.0, 1.0))
                  * float(np.clip(np.interp(v_rel_l, [0.50, 1.0], [0.0, 1.0]), 0.0, 1.0))
                  * float(np.clip(np.interp(a_lead_l, [0.25, 0.60], [0.0, 1.0]), 0.0, 1.0))
                )
            acc_ff = 0.18 * v_acc_w * a_acc_w * lead_acc_scale + lead_launch_extra * a_acc_w
          uh_ff = 0.0
          if math.isfinite(pitch) and pitch > 0.02 and v_ego < 12.5 and a_target_ff > 0.08:
            v_uh_w = float(np.clip(np.interp(v_ego, [2.5, 4.0, 9.5, 12.5], [0.0, 1.0, 0.80, 0.0]), 0.0, 1.0))
            a_uh_w = float(np.clip(np.interp(a_target_ff, [0.08, 0.30], [0.0, 1.0]), 0.0, 1.0))
            uh_ff = float(np.clip((pitch - 0.015) * 5.0, 0.0, 0.22)) * v_uh_w * a_uh_w
          output_accel = a_target_ff + min(acc_ff + uh_ff, 0.30)
        else:
          # Low-speed braking: lag-free torque-converter creep + downhill gravity FF,
          # with mild braking-only ki below 6 m/s (21.6 km/h).
          brk_fade = float(np.clip(np.interp(-a_target_ff, [0.05, 0.25], [0.0, 1.0]), 0.0, 1.0))
          if self.pid.i < -0.35 * brk_fade:
            self.pid.i = -0.35 * brk_fade
          uphill_creep_scale = float(np.clip(np.interp(pitch, [0.015, 0.045], [1.0, 0.45]), 0.45, 1.0)) if math.isfinite(pitch) else 1.0
          creep_ff = -float(np.clip(np.interp(v_ego, [0.0, 1.4, 3.0, 4.5], [0.18, 0.13, 0.07, 0.0]), 0.0, 0.18)) * brk_fade * uphill_creep_scale
          dh_ff = 0.0
          if math.isfinite(pitch) and pitch < -0.022:
            v_fade = float(np.clip(np.interp(v_ego, [10.0, 28.0], [1.0, 0.55]), 0.55, 1.0))
            dh_ff = float(np.clip((pitch + 0.018) * 7.5, -0.55, 0.0)) * v_fade * brk_fade
          output_accel = self.pid.update(error, speed=v_ego, feedforward=a_target_ff + creep_ff + dh_ff)
          if a_target_ff < -0.20 and self.pid.i > 0.0:
            self.pid.i = 0.0
      else:
        output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target_ff)
      if relief > 0.0 and output_accel < 0.0:
        # Preserve the ordinary PID exactly for positive commands and at 0%.
        # Do not integrate a speed error whose braking output we are suppressing.
        self.pid.i = previous_integral
        output_accel = self.pid.update(error, speed=CS.vEgo, feedforward=a_target_ff, freeze_integrator=True)
        output_accel = self.coasting.apply(output_accel, relief, DT_CTRL)
      else:
        self.coasting.reset()
        if (not self.stock_longitudinal_mode and not self.use_accel_pid and relief == 0.0
            and a_target_ff > 0.25 and output_accel > a_target_ff):
          v_kph = CS.vEgo * CV.MS_TO_KPH
          if v_kph > 35.0:
            overshoot_w = float(np.clip(np.interp(v_kph, [35.0, 50.0], [0.0, 1.0]), 0.0, 1.0))
            max_pid_overshoot = float(0.35 * (1.0 - overshoot_w) + 0.15 * overshoot_w)
            output_accel = min(output_accel, a_target_ff + max_pid_overshoot)

    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    return self.last_output_accel, a_target_ff, j_target_now
