"""
Task 2: Cost Evaluator
=======================

Implement cost functions that score the 504 candidate Frenet trajectories.
The evaluator returns a scalar cost for each candidate; the planner selects
the trajectory with the lowest total cost.

Required cost terms (6 pts total):
    collision   — hard penalty when the trajectory overlaps an agent bounding box
    goal        — remaining arc-length to a local goal; penalises short progress
    jerk        — mean squared Frenet jerk; penalises abrupt control changes
    feasibility — soft quadratic penalty for speed / accel / curvature limit violations
    centerline  — penalises lateral drift from the lane centre
    evaluate    — weighted assembly of all terms into a (N,) cost array

Total cost formula:
    C(τ) = w_collision   · c_collision(τ)
         + w_goal        · c_goal(τ)
         + w_jerk        · c_jerk(τ)
         + w_feasibility · c_feasibility(τ)
         + w_centerline  · c_centerline(τ)

Helpers in planner/collision.py (do NOT re-implement):
    geometric_collision_mask(trajectory, predictions, ego_size, ego_id)
        → boolean mask (T,) — True where SDC box overlaps any agent box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from waymax import datatypes

from planner.collision import geometric_collision_mask       # noqa: F401 — used in TODO 2.1
from planner.types import AgentPredictions
from planner.types import ReferencePath
from planner.types import TrajectorySample


@dataclass
class CostConfig:
    """Scalar weights for each cost term.

    Tune these after implementing the individual terms.
    A good starting point is to make w_collision very large so the safety
    filter dominates, and w_goal large enough to drive forward progress.

    Attributes:
        w_collision:   Weight for the hard collision cost.
        w_goal:        Weight for the goal-progress cost.
        w_jerk:        Weight for the jerk cost.
        w_feasibility: Weight for the feasibility cost.
        w_centerline:  Weight for the centerline deviation cost.
    """
    w_collision:   float = 1.0
    w_goal:        float = 1.0
    w_jerk:        float = 1.0
    w_feasibility: float = 1.0
    w_centerline:  float = 1.0


# ── TODO 2.1 — Collision cost ──────────────────────────────────────────────────

def collision_cost(
    trajectory:  TrajectorySample,
    predictions: AgentPredictions,
    ego_size:    tuple[float, float],
    ego_id:      int,
) -> float:
    """TODO(Task 2.1): Hard collision cost — 1.0 if any overlap occurs, else 0.0.

    Use geometric_collision_mask from planner.collision to obtain a boolean
    mask over all trajectory timesteps indicating oriented bounding-box overlap
    with predicted agent boxes.  Do NOT re-implement box geometry.
    Return 1.0 if any timestep has an overlap, 0.0 otherwise.

    Args:
        trajectory: One candidate trajectory.
        predictions: Future agent states (T, A, ...).
        ego_size: Ego (length, width) in metres.
        ego_id: Ego object ID to exclude from self-collision checks.

    Returns:
        1.0 if any overlap is detected, 0.0 otherwise.
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    mask = geometric_collision_mask(trajectory, predictions, ego_size, ego_id)
    return 1.0 if np.any(mask) else 0.0
    # ======= STUDENT TODO END (do not change code outside this block) =======


# ── TODO 2.2 — Goal progress cost ─────────────────────────────────────────────

def goal_cost(
    trajectory:     TrajectorySample,
    reference_path: ReferencePath,
) -> float:
    """TODO(Task 2.2): Goal progress cost — remaining arc-length to local goal.

    Clip the local goal to at most 35 m ahead of the trajectory start position
    (to avoid penalising long-range goals the horizon cannot reach), then
    return the non-negative shortfall: how far the trajectory end falls short
    of that clipped goal.  A trajectory that reaches or passes the goal gets
    a cost of zero.

    Args:
        trajectory: One candidate trajectory (Frenet s in trajectory.s).
        reference_path: Lane-level reference path (goal arc-length in goal_s).

    Returns:
        Non-negative remaining distance to the local goal (m).
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    start_s = trajectory.s[0]
    end_s = trajectory.s[-1]
    clipped_goal = min(reference_path.goal_s, start_s + 35.0)
    shortfall = max(0.0, clipped_goal - end_s)
    return float(shortfall)
    # ======= STUDENT TODO END (do not change code outside this block) =======


# ── TODO 2.3 — Jerk cost ──────────────────────────────────────────────────────

def jerk_cost(trajectory: TrajectorySample) -> float:
    """TODO(Task 2.3): Mean squared Frenet jerk.

    Penalise abrupt longitudinal and lateral control changes.  The
    trajectory already stores pre-computed third-derivative arrays
    trajectory.s_jerk (longitudinal) and trajectory.d_jerk (lateral).
    Return the mean of their squared sum across all timesteps.

    Args:
        trajectory: One candidate trajectory.

    Returns:
        Mean squared jerk scalar (m²/s⁶).
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    s_jerk_sq = np.square(trajectory.s_jerk)
    d_jerk_sq = np.square(trajectory.d_jerk)
    return float(np.mean(s_jerk_sq + d_jerk_sq))
    # ======= STUDENT TODO END (do not change code outside this block) =======


# ── TODO 2.4 — Feasibility cost ───────────────────────────────────────────────

def feasibility_cost(trajectory: TrajectorySample) -> float:
    """TODO(Task 2.4): Soft quadratic penalty for physical limit violations.

    Apply a separate mean squared penalty for each of three physical limits:
    speed (max 25 m/s), absolute acceleration (max 6 m/s²), and absolute
    curvature (max 0.25 m⁻¹).  Each penalty is zero when the limit is
    satisfied and grows quadratically with the excess.  Return the sum of
    all three penalties.  Use trajectory.speed, trajectory.accel, and
    trajectory.curvature.

    Args:
        trajectory: One candidate trajectory (speed, accel, curvature arrays).

    Returns:
        Non-negative feasibility penalty scalar.
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    speed_excess = np.maximum(0.0, trajectory.speed - 25.0)
    accel_excess = np.maximum(0.0, np.abs(trajectory.accel) - 6.0)
    curv_excess = np.maximum(0.0, np.abs(trajectory.curvature) - 0.25)
    return float(np.mean(np.square(speed_excess)) + np.mean(np.square(accel_excess)) + np.mean(np.square(curv_excess)))
    # ======= STUDENT TODO END (do not change code outside this block) =======


# ── TODO 2.5 — Centerline cost ────────────────────────────────────────────────

def centerline_cost(
    trajectory:     TrajectorySample,
    reference_path: ReferencePath,
) -> float:
    """TODO(Task 2.6): Centerline deviation cost — penalises lateral drift.

    Penalise trajectories that drift away from the lane centre using the
    Frenet lateral offset d (trajectory.d) at each timestep.  Add a second
    term that penalises large terminal lane-change targets (trajectory.target_offset)
    to discourage aggressive offset commands.  The second term is weighted at 0.5.

    Args:
        trajectory: One candidate trajectory (Frenet d in trajectory.d,
                    target lateral offset in trajectory.target_offset).
        reference_path: Unused; included for API consistency.

    Returns:
        Non-negative centerline deviation scalar (m²).
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    d_sq_mean = np.mean(np.square(trajectory.d))
    terminal_penalty = 0.5 * (trajectory.target_offset ** 2)
    return float(d_sq_mean + terminal_penalty)
    # ======= STUDENT TODO END (do not change code outside this block) =======


# ── TODO 2.6 — Weighted cost assembly ─────────────────────────────────────────

def evaluate(
    trajectories:   list[TrajectorySample],
    predictions:    AgentPredictions,
    reference_path: ReferencePath,
    state:          datatypes.SimulatorState,
    weights:        CostConfig = None,
) -> np.ndarray:
    """TODO(Task 2.7): Assemble the weighted total cost for each candidate.

    Call each of the six cost functions above for every trajectory, multiply
    each term by its weight from CostConfig, sum them, and return a 1-D array
    of length N.  The planner calls argmin on this array to select the best
    trajectory.

    To read the ego geometry needed by collision_cost,
    extract the SDC index from state.object_metadata.is_sdc, then read length
    and width from state.sim_trajectory at the current timestep, and the
    object ID from state.object_metadata.ids.

    Args:
        trajectories: List of N candidate TrajectorySample objects.
        predictions: Future agent states for collision checking.
        reference_path: Lane-level reference path (needed for goal_cost and centerline_cost).
        state: Current simulator state (used to read ego geometry and id).
        weights: Cost weights (uses CostConfig defaults if None).

    Returns:
        costs: NumPy array of shape (N,) with one scalar cost per candidate.
               Lower is better.
    """
    # ======= STUDENT TODO START (edit only inside this block) =======
    if weights is None:
        weights = CostConfig()

    sdc_mask = np.asarray(state.object_metadata.is_sdc).astype(bool)
    ego_idx = int(np.flatnonzero(sdc_mask)[0])
    timestep = int(state.timestep)
    
    length = float(state.sim_trajectory.length[ego_idx, timestep])
    width = float(state.sim_trajectory.width[ego_idx, timestep])
    ego_size = (length, width)
    ego_id = int(state.object_metadata.ids[ego_idx])

    costs = np.zeros(len(trajectories), dtype=float)
    for i, traj in enumerate(trajectories):
        c_col = collision_cost(traj, predictions, ego_size, ego_id)
        c_goal = goal_cost(traj, reference_path)
        c_jerk = jerk_cost(traj)
        c_feas = feasibility_cost(traj)
        c_cent = centerline_cost(traj, reference_path)
        
        costs[i] = (
            weights.w_collision * c_col +
            weights.w_goal * c_goal +
            weights.w_jerk * c_jerk +
            weights.w_feasibility * c_feas +
            weights.w_centerline * c_cent
        )

    return costs
    # ======= STUDENT TODO END (do not change code outside this block) =======
