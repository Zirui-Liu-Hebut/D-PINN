"""Actual-update directional proposals with occasional paired multi-step checks.

No reference solution or held-out solution error is inspected. Every provisional
update uses the engine's real optimizer and remains charged after restoration.
The retained branch is adopted without replay; phase costs are disjoint, while
``retained_model_updates`` reports advancement along the adopted trajectory.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch


_CANDIDATES = (None, (.5, .25, .25), (.25, .5, .25), (.25, .25, .5))


@dataclass(frozen=True)
class ABConfig:
    calibration_every: int = 5
    calibration_steps: int = 20
    calibration_fraction: float = .10
    calibration_min_relative_gain: float = .001
    prediction_relative_tolerance: float = 1e-6

    def __post_init__(self):
        for key in ("calibration_every", "calibration_steps"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("calibration_fraction", "calibration_min_relative_gain",
                    "prediction_relative_tolerance"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if not 0 <= self.calibration_fraction <= .10:
            raise ValueError("calibration_fraction must be between zero and 0.10")
        if not 0 <= self.calibration_min_relative_gain < 1:
            raise ValueError("calibration_min_relative_gain must be in [0, 1)")
        if self.prediction_relative_tolerance < 0:
            raise ValueError("prediction_relative_tolerance must be nonnegative")


class _NoBudget(RuntimeError):
    pass


def _allocation(value):
    return None if value is None else list(value)


def _score(engine):
    value = float(engine.metrics["score"])
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite independent monitor score")
    return value


def _cost(engine):
    return {key: int(value) for key, value in engine.cost.items()}


def _budget_exception(error):
    # Engine implementations may use their existing BudgetExhausted class.
    return isinstance(error, _NoBudget) or type(error).__name__ == "BudgetExhausted"


class ABController:
    """Controller contract: ``step(engine, commit_steps=100) -> JSON record``.

    ``engine.restore`` must preserve paid costs and deadlines. The engine must
    expose capture, restore, parameters, monitor_objective, advance, can_spend,
    charge_validation_backward, metrics, model_step, and a cost dictionary.
    Snapshots and the controller state must be saved together for continuation.
    """

    def __init__(self, config: ABConfig | Mapping | None = None):
        self.config = config if isinstance(config, ABConfig) else ABConfig(**dict(config or {}))
        self.decisions = 0
        self.calibrations = 0
        self.calibration_rejections = 0
        self.retained_updates = 0
        self.last_record = None

    @staticmethod
    def _advance(engine, allocation, steps, phase):
        if not engine.can_spend(steps):
            raise _NoBudget("Insufficient updates or wall time")
        start, paid = int(engine.model_step), int(engine.cost["paid_updates"])
        result = engine.advance(allocation=allocation, steps=steps, phase=phase)
        if int(engine.model_step) != start + steps:
            raise RuntimeError("advance must advance exactly the requested model steps")
        if int(engine.cost["paid_updates"]) < paid + steps:
            raise RuntimeError("Provisional work must be charged and nonrefundable")
        return result

    def _calibration_allowed(self, engine, steps):
        # Check the whole two-branch charge, not an amortized future allowance.
        added = 2 * steps
        used = int(engine.cost.get("calibration_updates", 0))
        paid = int(engine.cost["paid_updates"])
        return used + added <= self.config.calibration_fraction * (paid + added) + 1e-12

    def step(self, engine, commit_steps=100):
        if isinstance(commit_steps, bool) or not isinstance(commit_steps, int) or commit_steps < 1:
            raise ValueError("commit_steps must be a positive integer")
        cfg = self.config
        started_step = int(engine.model_step)
        before_cost = _cost(engine)
        result = {"controller": "actual_update_ab", "decision": self.decisions + 1,
                  "start_model_step": started_step, "requested_model_updates": commit_steps,
                  "cost_before": before_cost, "candidates": [], "calibration": None,
                  "selected_allocation": None, "status": "budget_stop"}
        # Four one-step trials plus the remaining selected trajectory.
        if not engine.can_spend(len(_CANDIDATES) + commit_steps - 1):
            return self._finish(engine, result, before_cost, started_step, count=False)

        root = engine.capture()
        safe_state = root
        selected, retained = None, 0
        best_predicted, best_state = -math.inf, None
        parameters = tuple(p for p in engine.parameters if p.requires_grad)
        if not parameters:
            raise ValueError("The model has no trainable parameters")
        original = tuple(p.detach().clone() for p in parameters)
        try:
            # Compute one common derivative at the root, never at trial states.
            objective = engine.monitor_objective()
            if objective.numel() != 1 or not bool(torch.isfinite(objective).all()):
                raise FloatingPointError("The monitor objective must be a finite scalar")
            result["root_objective"] = float(objective.detach())
            engine.charge_validation_backward()
            gradient = torch.autograd.grad(objective, parameters, allow_unused=True)
            gradient = tuple(torch.zeros_like(p) if g is None else g.detach()
                             for p, g in zip(parameters, gradient))
            if not all(bool(torch.isfinite(g).all()) for g in gradient):
                raise FloatingPointError("Nonfinite monitor gradient")
            del objective
            for index, candidate in enumerate(_CANDIDATES):
                engine.restore(root)
                self._advance(engine, candidate, 1, "proposal")
                with torch.no_grad():
                    # Float64 reduction avoids loss when the actual update is small.
                    terms = [-(g.double() * (p.detach() - old).double()).sum()
                             for g, p, old in zip(gradient, parameters, original)]
                    predicted = float(sum(terms))
                if not math.isfinite(predicted):
                    raise FloatingPointError("Nonfinite directional prediction")
                trial = {"index": index, "allocation": _allocation(candidate),
                         "predicted_gain": predicted, "actual_one_step_score": _score(engine)}
                result["candidates"].append(trial)
                tolerance = cfg.prediction_relative_tolerance * max(abs(predicted), abs(best_predicted)
                                  if math.isfinite(best_predicted) else 0.0, 1e-30)
                if best_state is None or predicted > best_predicted + tolerance:
                    best_predicted, selected = predicted, candidate
                    best_state = engine.capture()
            result["ranking"] = [r["index"] for r in sorted(result["candidates"],
                                  key=lambda row: (-row["predicted_gain"], row["index"]))]
            result["predicted_winner"] = _allocation(selected)
            result["predicted_gain"] = best_predicted
            safe_state = best_state
            engine.restore(safe_state)
            retained = 1

            due = (self.decisions + 1) % cfg.calibration_every == 0
            horizon = min(cfg.calibration_steps, commit_steps)
            reason = ("not_due" if not due else "joint_predicted_best" if selected is None else
                      "calibration_fraction_limit" if not self._calibration_allowed(engine, horizon) else
                      "budget_limit" if not engine.can_spend(2 * horizon + commit_steps - horizon) else None)
            if reason is None:
                predicted_allocation = selected
                paired = {"status": "started", "horizon": horizon,
                          "candidate_allocation": _allocation(predicted_allocation),
                          "cost_before": _cost(engine)}
                result["calibration"] = paired
                # Both paths restart at the SAME complete pre-proposal state.
                engine.restore(root)
                self._advance(engine, None, horizon, "calibration")
                joint_score, joint_state = _score(engine), engine.capture()
                engine.restore(root)
                self._advance(engine, predicted_allocation, horizon, "calibration")
                candidate_score = _score(engine)
                gain = joint_score - candidate_score
                required = cfg.calibration_min_relative_gain * max(abs(joint_score), 1e-30)
                accepted = gain > required
                if accepted:
                    safe_state = engine.capture()
                else:
                    selected, safe_state = None, joint_state
                engine.restore(safe_state)
                retained = horizon
                self.calibrations += 1
                self.calibration_rejections += int(not accepted)
                paired.update(status="complete", joint_score=joint_score,
                              candidate_score=candidate_score, measured_gain=gain,
                              minimum_gain=required, accepted=accepted, cost_after=_cost(engine))
            else:
                result["calibration"] = {"status": "skipped", "reason": reason}

            remaining = commit_steps - retained
            if remaining:
                self._advance(engine, selected, remaining, "committed")
                safe_state = engine.capture()
            result["status"] = "complete"
        except Exception as error:
            # Never accidentally retain the last trial or a partly compared pair.
            engine.restore(safe_state)
            if not _budget_exception(error):
                raise
            result["status"] = "budget_stop"
            result["stop_reason"] = str(error)
            if result["calibration"] and result["calibration"].get("status") == "started":
                result["calibration"]["status"] = "incomplete"
        result["selected_allocation"] = _allocation(selected)
        return self._finish(engine, result, before_cost, started_step,
                            count=int(engine.model_step) > started_step)

    def _finish(self, engine, result, before_cost, started_step, count):
        after = _cost(engine)
        retained = int(engine.model_step) - started_step
        result.update(end_model_step=int(engine.model_step), retained_model_updates=retained,
                      final_score=_score(engine), cost_after=after,
                      cost_delta={key: after.get(key, 0) - before_cost.get(key, 0)
                                  for key in set(after) | set(before_cost)})
        result["calibration_paid_fraction"] = (after.get("calibration_updates", 0) /
                                                max(after["paid_updates"], 1))
        if count:
            self.decisions += 1
            self.retained_updates += retained
        self.last_record = deepcopy(result)
        return result

    def state_dict(self):
        return {"version": 1, "config": asdict(self.config), "decisions": self.decisions,
                "calibrations": self.calibrations, "calibration_rejections": self.calibration_rejections,
                "retained_updates": self.retained_updates, "last_record": deepcopy(self.last_record)}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported AB controller state")
        if state.get("config") != asdict(self.config):
            raise ValueError("AB controller configuration differs from saved state")
        fields = ("decisions", "calibrations", "calibration_rejections", "retained_updates")
        for key in fields:
            value = state.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid saved {key}")
        if state["calibration_rejections"] > state["calibrations"] or state["calibrations"] > state["decisions"]:
            raise ValueError("Invalid saved calibration counts")
        # Reject non-JSON-safe numeric records rather than propagating NaN scores.
        import json
        json.dumps(state.get("last_record"), allow_nan=False)
        for key in fields:
            setattr(self, key, state[key])
        self.last_record = deepcopy(state.get("last_record"))
