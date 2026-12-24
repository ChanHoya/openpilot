"""openpilot 1.0 Smart Lead Planner MPC (vision + radar residual fusion, reusing Carrot Acados OCP)."""

from __future__ import annotations

import math
import time
import numpy as np

from openpilot.cereal import log
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.radar_constants import LEAD_ACCEL_TAU
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import (
  ACADOS_SOLVER_TYPE,
  A_CHANGE_FACTORS,
  CONSTR_DIM,
  COST_DIM,
  COST_E_DIM,
  FCW_IDXS,
  MODEL_NAME,
  N,
  PARAM_DIM,
  T_DIFFS,
  T_IDXS,
  X_DIM,
  AcadosOcpSolverCython,
  desired_follow_distance,
)
from openpilot.selfdrive.modeld.constants import ModelConstants

LongitudinalPlanSource = log.LongitudinalPlan.LongitudinalPlanSource
MPC_SOURCES = (LongitudinalPlanSource.lead0, LongitudinalPlanSource.lead1)

X_EGO_OBSTACLE_COST = 3.0
X_EGO_COST = 0.0
V_EGO_COST = 0.0
A_EGO_COST = 0.0
J_EGO_COST = 5.0
A_CHANGE_COST = 200.0
DANGER_ZONE_COST = 100.0
CRASH_DISTANCE = 0.25
LEAD_DANGER_FACTOR = 0.75
LIMIT_COST = 1e6

COMFORT_BRAKE = 2.5
STOP_DISTANCE = 6.0
MIN_X_LEAD_FACTOR = 0.5

# openpilot 1.0 vision + radar fusion
RADAR_RESIDUAL_DECAY_T = 2.0
RADAR_RESIDUAL_W = np.exp(-T_IDXS / RADAR_RESIDUAL_DECAY_T)
CLIP_MODEL_LEAD_ACCEL = 2.0
LEAD_FALLBACK_RANGE = [2.5, 3.5]
RADAR_TO_CAMERA = 1.52


def _personality_key(personality) -> int:
  return int(getattr(personality, "raw", personality))


def get_jerk_factor(personality=log.LongitudinalPersonality.standard) -> float:
  key = _personality_key(personality)
  if key == int(log.LongitudinalPersonality.aggressive):
    return 0.70
  if key in (
    int(log.LongitudinalPersonality.standard),
    int(log.LongitudinalPersonality.relaxed),
    int(log.LongitudinalPersonality.moreRelaxed),
  ):
    return 1.0
  return 1.0


def get_T_FOLLOW(personality=log.LongitudinalPersonality.standard, v_ego: float | None = None) -> float:
  key = _personality_key(personality)
  has_v = v_ego is not None and math.isfinite(float(v_ego))
  if key == int(log.LongitudinalPersonality.aggressive):
    if has_v:
      return float(np.interp(float(v_ego), [2.0, 14.0], [0.95, 1.05]))
    return 1.05
  if key == int(log.LongitudinalPersonality.standard):
    if has_v:
      return float(np.interp(float(v_ego), [2.0, 14.0], [1.12, 1.30]))
    return 1.30
  if key == int(log.LongitudinalPersonality.relaxed):
    return 1.50
  if key == int(log.LongitudinalPersonality.moreRelaxed):
    return 1.75
  return 1.30


def get_STOP_DISTANCE(personality=log.LongitudinalPersonality.standard, v_ego: float | None = None,
                      pitch: float = 0.0) -> float:
  key = _personality_key(personality)
  has_v = v_ego is not None and math.isfinite(float(v_ego))
  if key == int(log.LongitudinalPersonality.aggressive):
    base_stop = float(np.interp(float(v_ego), [0.0, 14.0], [3.5, STOP_DISTANCE])) if has_v else STOP_DISTANCE
  elif key == int(log.LongitudinalPersonality.standard):
    base_stop = float(np.interp(float(v_ego), [0.0, 14.0], [3.8, STOP_DISTANCE])) if has_v else STOP_DISTANCE
  elif key == int(log.LongitudinalPersonality.relaxed):
    base_stop = float(np.interp(float(v_ego), [0.0, 14.0], [4.6, STOP_DISTANCE])) if has_v else STOP_DISTANCE
  else:
    base_stop = STOP_DISTANCE
  dh_margin = 0.0
  if math.isfinite(pitch) and pitch < -0.025:
    dh_margin = float(np.clip(np.interp(-pitch, [0.025, 0.075], [0.0, 0.8]), 0.0, 0.8))
  return base_stop + dh_margin


def get_stopped_equivalence_factor(v_lead, brake: float = COMFORT_BRAKE):
  return (v_lead ** 2) / (2.0 * brake)


def get_safe_obstacle_distance(v_ego, t_follow: float):
  return (v_ego ** 2) / (2.0 * COMFORT_BRAKE) + t_follow * v_ego + STOP_DISTANCE


def _radar_lead_active(radar_lead) -> bool:
  if radar_lead is None:
    return False
  return bool(getattr(radar_lead, "status", getattr(radar_lead, "present", False)))


def _effective_vision_prob(model_lead, radar_lead, x_lead: float, v_lead: float) -> float:
  raw_prob = float(getattr(radar_lead, "modelProb", 0.0))
  model_prob = raw_prob if math.isfinite(raw_prob) else 0.0
  if model_prob <= 0.5 and model_lead is not None:
    ml_prob = float(getattr(model_lead, "prob", 0.0))
    ml_x = getattr(model_lead, "x", ())
    ml_v = getattr(model_lead, "v", ())
    if math.isfinite(ml_prob) and ml_prob > 0.5 and len(ml_x) > 0 and len(ml_v) > 0:
      vis_d = float(ml_x[0]) - RADAR_TO_CAMERA
      vis_v = float(ml_v[0])
      d_tol = max(10.0, 0.25 * max(x_lead, 10.0))
      v_tol = max(6.0, 0.35 * max(abs(v_lead), 5.0))
      if (math.isfinite(vis_d) and math.isfinite(vis_v)
          and abs(vis_d - x_lead) <= d_tol and abs(vis_v - v_lead) <= v_tol):
        model_prob = max(model_prob, ml_prob)
  return model_prob


class StockLongitudinalMpc:
  """openpilot 1.0 LongitudinalMpc backed by the compiled PARAM_DIM=8 Acados OCP."""

  def __init__(self, dt: float = DT_MDL, solver=None):
    self.dt = float(dt)
    if solver is not None:
      self.solver = solver
    elif AcadosOcpSolverCython is not None:
      self.solver = AcadosOcpSolverCython(MODEL_NAME, ACADOS_SOLVER_TYPE, N)
    else:
      raise RuntimeError("AcadosOcpSolverCython is not built")
    self._cost_key = None
    self._cost_solver = None
    self.t_follow = get_T_FOLLOW()
    self.stop_distance = STOP_DISTANCE
    self.desired_distance = 0.0
    self.a_change_cost = A_CHANGE_COST
    self.reset()
    self.source = LongitudinalPlanSource.cruise

  def reset(self) -> None:
    self._cost_key = None
    self._cost_solver = None
    self.solver.reset()

    self.x_sol = np.zeros((N + 1, X_DIM))
    self.u_sol = np.zeros((N, 1))
    self.v_solution = np.zeros(N + 1)
    self.a_solution = np.zeros(N + 1)
    self.j_solution = np.zeros(N)
    self.a_prev = np.array(self.a_solution)
    self.yref = np.zeros((N + 1, COST_DIM))

    for i in range(N):
      self.solver.cost_set(i, "yref", self.yref[i])
    self.solver.cost_set(N, "yref", self.yref[N][:COST_E_DIM])

    self.params = np.zeros((N + 1, PARAM_DIM))
    for i in range(N + 1):
      self.solver.set(i, "x", np.zeros(X_DIM))

    self.last_cloudlog_t = 0.0
    self.crash_cnt = 0.0
    self.solution_status = 0
    self.solve_time = 0.0
    self.x0 = np.zeros(X_DIM)
    self.set_weights()

  def set_cost_weights(self, cost_weights, constraint_cost_weights) -> None:
    values = tuple(float(v) for v in (*cost_weights, *constraint_cost_weights))
    key = values if all(math.isfinite(v) for v in values) else None
    if key is not None and key == self._cost_key and self.solver is self._cost_solver:
      return
    self._cost_key = None

    W = np.asfortranarray(np.diag(cost_weights))
    for i in range(N):
      W[4, 4] = cost_weights[4] * A_CHANGE_FACTORS[i]
      self.solver.cost_set(i, "W", W)
    self.solver.cost_set(N, "W", np.copy(W[:COST_E_DIM, :COST_E_DIM]))

    Zl = np.array(constraint_cost_weights)
    for i in range(N):
      self.solver.cost_set(i, "Zl", Zl)

    self._cost_key = key
    self._cost_solver = self.solver

  def set_weights(self, prev_accel_constraint: bool = True, personality=log.LongitudinalPersonality.standard) -> None:
    jerk_factor = get_jerk_factor(personality)
    a_change_cost = A_CHANGE_COST if prev_accel_constraint else 0.0
    self.a_change_cost = float(a_change_cost)
    cost_weights = [
      X_EGO_OBSTACLE_COST,
      X_EGO_COST,
      V_EGO_COST,
      A_EGO_COST,
      jerk_factor * a_change_cost,
      jerk_factor * J_EGO_COST,
    ]
    constraint_cost_weights = [LIMIT_COST, LIMIT_COST, LIMIT_COST, DANGER_ZONE_COST]
    assert len(constraint_cost_weights) == CONSTR_DIM
    self.set_cost_weights(cost_weights, constraint_cost_weights)

  def set_cur_state(self, v: float, a: float) -> None:
    v_prev = self.x0[1]
    self.x0[1] = v
    self.x0[2] = a
    if abs(v_prev - v) > 2.0:
      for i in range(N + 1):
        self.solver.set(i, "x", self.x0)

  @staticmethod
  def integrate_lead(x_lead: float, v_lead: float, a_lead_traj: np.ndarray) -> np.ndarray:
    v_lead_traj = np.clip(v_lead + np.cumsum(T_DIFFS * a_lead_traj), 0.0, 1e8)
    x_lead_traj = x_lead + np.cumsum(T_DIFFS * v_lead_traj)
    return np.column_stack((x_lead_traj, v_lead_traj))

  def process_lead(self, model_lead, radar_lead, *, e2e_accel: float | None = None) -> np.ndarray:
    v_ego = self.x0[1]
    lead_active = _radar_lead_active(radar_lead)
    if lead_active:
      x_lead = float(radar_lead.dRel)
      v_lead = float(radar_lead.vLead)
      a_lead = float(radar_lead.aLeadK)
      a_lead_tau = float(radar_lead.aLeadTau) if float(getattr(radar_lead, "aLeadTau", 0.0)) > 0.0 else LEAD_ACCEL_TAU
      model_prob = _effective_vision_prob(model_lead, radar_lead, x_lead, v_lead)
    else:
      x_lead = 50.0
      v_lead = v_ego + 10.0
      a_lead = 0.0
      a_lead_tau = LEAD_ACCEL_TAU
      model_prob = 0.0

    # Far SCC11 (yRel == 0) uncorroborated phantom-brake guard: prevent noisy
    # adjacent/oncoming radar decel spikes from causing panic brakes when vision
    # and E2E both indicate a clear path.
    if (lead_active and bool(getattr(radar_lead, "radar", False))
        and abs(float(getattr(radar_lead, "yRel", 0.0))) < 1e-3
        and x_lead > 35.0 and model_prob < 0.35
        and e2e_accel is not None and math.isfinite(e2e_accel) and e2e_accel > -0.25):
      a_lead = max(a_lead, -0.5)

    min_x_lead = MIN_X_LEAD_FACTOR * (v_ego + v_lead) * (v_ego - v_lead) / (-ACCEL_MIN * 2.0)
    x_lead = float(np.clip(x_lead, min_x_lead, 1e8))
    v_lead = float(np.clip(v_lead, 0.0, 1e8))
    a_lead = float(np.clip(a_lead, -10.0, 5.0))

    # Radar-only exponentially damped lead trajectory
    a_radar = a_lead * np.exp(-a_lead_tau * (T_IDXS ** 2) / 2.0)
    radar_xv = self.integrate_lead(x_lead, v_lead, a_radar)

    model_a = getattr(model_lead, "a", ()) if model_lead is not None else ()
    if model_lead is not None and model_prob > 0.5 and len(model_a) == len(ModelConstants.LEAD_T_IDXS):
      a_model = np.interp(T_IDXS, ModelConstants.LEAD_T_IDXS, np.clip(model_a, -10.0, CLIP_MODEL_LEAD_ACCEL))
      a_lead_traj = np.clip(
        a_model + (a_lead - a_model[0]) * RADAR_RESIDUAL_W,
        -10.0,
        np.maximum(a_radar, CLIP_MODEL_LEAD_ACCEL),
      )
      lead_xv = self.integrate_lead(x_lead, v_lead, a_lead_traj)

      # Smoothly fall back to the more pessimistic radar trajectory when radar requires hard braking
      x_obs_radar = radar_xv[0, 0] + get_stopped_equivalence_factor(radar_xv[0, 1], brake=max(-ACCEL_MIN, -a_lead))
      d_hi, d_lo = (STOP_DISTANCE + get_stopped_equivalence_factor(v_ego, brake=a) for a in LEAD_FALLBACK_RANGE)
      w = float(np.interp(x_obs_radar, [d_lo, d_hi + 0.5], [1.0, 0.0]))

      x_obs_fused_comfort = lead_xv[:, 0] + get_stopped_equivalence_factor(lead_xv[:, 1])
      x_obs_radar_comfort = radar_xv[:, 0] + get_stopped_equivalence_factor(radar_xv[:, 1])
      pessimistic = np.where((x_obs_radar_comfort < x_obs_fused_comfort)[:, None], radar_xv, lead_xv)
      lead_xv = (1.0 - w) * lead_xv + w * pessimistic
      return lead_xv

    return radar_xv

  def update(self, modelV2, radarstate, personality=log.LongitudinalPersonality.standard,
             *, e2e_accel: float | None = None, pitch: float = 0.0) -> None:
    t_follow = get_T_FOLLOW(personality, v_ego=float(self.x0[1]))
    stop_dist = get_STOP_DISTANCE(personality, v_ego=float(self.x0[1]), pitch=pitch)
    self.t_follow = t_follow
    self.stop_distance = stop_dist

    leads_v3 = getattr(modelV2, "leadsV3", ()) if modelV2 is not None else ()
    lead_v3_0 = leads_v3[0] if len(leads_v3) > 0 else None
    lead_v3_1 = leads_v3[1] if len(leads_v3) > 1 else None

    lead_xv_0 = self.process_lead(lead_v3_0, radarstate.leadOne, e2e_accel=e2e_accel)
    lead_xv_1 = self.process_lead(lead_v3_1, radarstate.leadTwo, e2e_accel=e2e_accel)

    lead_0_obstacle = lead_xv_0[:, 0] + get_stopped_equivalence_factor(lead_xv_0[:, 1])
    lead_1_obstacle = lead_xv_1[:, 0] + get_stopped_equivalence_factor(lead_xv_1[:, 1])

    x_obstacles = np.column_stack([lead_0_obstacle, lead_1_obstacle])
    lead_idx = int(np.argmin(x_obstacles[0]))
    self.source = MPC_SOURCES[lead_idx]

    selected_lead = radarstate.leadTwo if lead_idx == 1 else radarstate.leadOne
    if _radar_lead_active(selected_lead):
      self.desired_distance = float(
        desired_follow_distance(self.x0[1], float(selected_lead.vLead), COMFORT_BRAKE, stop_dist, t_follow)
      )
    else:
      self.desired_distance = 0.0

    self.yref[:, :] = 0.0
    for i in range(N):
      self.solver.set(i, "yref", self.yref[i])
    self.solver.set(N, "yref", self.yref[N][:COST_E_DIM])

    self.params[:, 0] = ACCEL_MIN
    self.params[:, 1] = ACCEL_MAX
    self.params[:, 2] = np.min(x_obstacles, axis=1)
    self.params[:, 3] = np.copy(self.a_prev)
    self.params[:, 4] = t_follow
    self.params[:, 5] = LEAD_DANGER_FACTOR
    # Populate Carrot's extra 2 OCP slots with exact openpilot 1.0 constants
    self.params[:, 6] = COMFORT_BRAKE
    self.params[:, 7] = stop_dist

    self.run()
    if (
      _radar_lead_active(radarstate.leadOne)
      and np.any(lead_xv_0[FCW_IDXS, 0] - self.x_sol[FCW_IDXS, 0] < CRASH_DISTANCE)
      and _effective_vision_prob(lead_v3_0, radarstate.leadOne, float(radarstate.leadOne.dRel), float(radarstate.leadOne.vLead)) > 0.9
    ):
      self.crash_cnt += 1
    else:
      self.crash_cnt = 0

  def run(self) -> None:
    for i in range(N + 1):
      self.solver.set(i, "p", self.params[i])
    self.solver.constraints_set(0, "lbx", self.x0)
    self.solver.constraints_set(0, "ubx", self.x0)

    self.solution_status = self.solver.solve()
    self.solve_time = float(self.solver.get_stats("time_tot")[0])

    for i in range(N + 1):
      self.x_sol[i] = self.solver.get(i, "x")
    for i in range(N):
      self.u_sol[i] = self.solver.get(i, "u")

    self.v_solution = self.x_sol[:, 1]
    self.a_solution = self.x_sol[:, 2]
    self.j_solution = self.u_sol[:, 0]

    self.a_prev = np.interp(T_IDXS + self.dt, T_IDXS, self.a_solution)

    t = time.monotonic()
    if self.solution_status != 0:
      if t > self.last_cloudlog_t + 5.0:
        self.last_cloudlog_t = t
        cloudlog.warning(f"Stock long mpc reset, solution_status: {self.solution_status}")
      self.reset()
