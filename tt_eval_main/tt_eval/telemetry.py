"""Per-call timing and FLOP accounting from a model- and geometry-bound cost profile.

A profile lists per-call or per-step TFLOPs for each role. ``count_roles``
restricts the total to the listed roles (e.g. image-generator FLOPs only);
otherwise every call must have a matching cost or the total is unknown.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path


class Recorder:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def wrap(self, target, role, model=None):
        recorder = self

        class Metered:
            def __getattr__(self, name):
                original = getattr(target, name)
                if name not in {"chat", "generate", "edit", "yes_probability"}:
                    return original

                def call(*args, **kwargs):
                    event = {
                        "role": ("t2i" if name == "generate" else "i2i") if role == "image" else role,
                        "model": model,
                        "steps": kwargs.get("steps"),
                        "size": kwargs.get("size"),
                        "true_cfg_scale": kwargs.get("true_cfg_scale"),
                    }
                    if role == "image" and not getattr(target, "supports_step_controls", True):
                        event["steps"] = None
                        event["true_cfg_scale"] = None
                    if role == "image" and not getattr(target, "supports_exact_size", True):
                        event["requested_size"] = event["size"]
                        event["size"] = "provider_default"
                    started = time.monotonic()
                    try:
                        result = original(*args, **kwargs)
                        event["status"] = "ok"
                        return result
                    except Exception as exc:
                        event.update(status="error", error_type=type(exc).__name__)
                        raise
                    finally:
                        event["seconds"] = time.monotonic() - started
                        if name == "chat":
                            event["call"] = dict(getattr(target, "last_call", {}))
                        with recorder.lock:
                            recorder.events.append(event)

                return call

        return Metered()


def load_cost_profile(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    if not data.get("label") or not data.get("scope") or not isinstance(data.get("components"), dict):
        raise ValueError("Cost profile needs label, scope, components")
    for role, item in data["components"].items():
        if not item.get("model"):
            raise ValueError(f"Cost profile {role} needs an exact model ID")
        if "steps" in item and (type(item["steps"]) is not int or item["steps"] < 1):
            raise ValueError("Cost profile steps must be a positive integer")
        for key in ("tflops_per_call", "tflops_per_step", "tflops_first_step"):
            if item.get(key) is not None and (
                not isinstance(item[key], (int, float)) or not math.isfinite(item[key]) or item[key] < 0
            ):
                raise ValueError("FLOP estimates must be finite and nonnegative")
        if item.get("tflops_per_call") is not None and item.get("tflops_per_step") is not None:
            raise ValueError("Specify per-call OR per-step FLOPs")
        if item.get("tflops_first_step") is not None and item.get("tflops_per_step") is None:
            raise ValueError("tflops_first_step needs tflops_per_step for the later steps")
    roles = data.get("count_roles")
    if roles is not None:
        if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r for r in roles):
            raise ValueError("count_roles must be a non-empty list of role names")
        missing = sorted(set(roles) - set(data["components"]))
        if missing:
            raise ValueError(f"count_roles without a component: {', '.join(missing)}")
    return data


def summarize(events, profile=None):
    counts, seconds = {}, {}
    partial, unknown = 0.0, []
    retry_affected_calls = 0
    uncertainty_reasons = set()
    counted = set((profile or {}).get("count_roles") or [])
    for event in events:
        role = event["role"]
        counts[role] = counts.get(role, 0) + 1
        seconds[role] = seconds.get(role, 0.0) + event["seconds"]
        if counted and role not in counted:
            continue  # outside the profile's declared FLOP scope
        component = (profile or {}).get("components", {}).get(role, {})
        model = event.get("model")
        if isinstance(model, dict):
            model = model.get(role)
        estimate = None
        matches = component.get("model") == model and (
            event.get("size") is None or component.get("size") == event["size"]
        )
        if "true_cfg_scale" in component and component["true_cfg_scale"] != event.get("true_cfg_scale"):
            matches = False
        if matches and "steps" in component and component["steps"] != event.get("steps"):
            matches = False
            uncertainty_reasons.add("profile_steps_mismatch")
        if (
            matches
            and role in {"t2i", "i2i"}
            and event.get("steps") is not None
            and component.get("tflops_per_call") is not None
            and "steps" not in component
        ):
            # A fixed image-call estimate cannot transfer between, for example,
            # 8-step and 50-step calls. Per-step component estimates may span
            # step counts; their declared scope must exclude unmodelled fixed work.
            matches = False
            uncertainty_reasons.add("image_per_call_profile_missing_steps")
        attempts = (event.get("call") or {}).get("attempts", 1)
        retry_uncertain = isinstance(attempts, int) and attempts > 1
        retry_affected_calls += int(retry_uncertain)
        if retry_uncertain:
            uncertainty_reasons.add("retried_requests_have_unknown_server_work")
        # A timeout or server error can occur after compute was spent. A later
        # successful response gives no bound on the earlier attempt's work.
        if matches and event["status"] == "ok" and not retry_uncertain:
            if component.get("tflops_per_call") is not None:
                estimate = component["tflops_per_call"]
            elif component.get("tflops_per_step") is not None and event.get("steps") is not None:
                # Models that compute shared context once (e.g. Qwen-Image-2.1's text and input-image KV cache)
                # state a separate first-step cost; tflops_per_step then covers each later step.
                first = component.get("tflops_first_step")
                if first is None:
                    estimate = component["tflops_per_step"] * event["steps"]
                else:
                    estimate = first + component["tflops_per_step"] * (event["steps"] - 1)
        if estimate is None:
            unknown.append(role)
        else:
            partial += estimate
    return {
        "calls": counts,
        "service_seconds_by_role": seconds,
        "visual_calls": counts.get("t2i", 0) + counts.get("i2i", 0),
        "estimated_tflops": partial if profile and not unknown else None,
        "known_component_tflops": partial if profile else None,
        "unestimated_calls": len(unknown),
        "unestimated_roles": sorted(set(unknown)),
        "retry_affected_calls": retry_affected_calls,
        "flops_uncertainty_reasons": sorted(uncertainty_reasons),
        "flops_counted_roles": sorted(counted) if counted else None,
        "flops_profile": profile.get("label") if profile else None,
        "flops_scope": profile.get("scope") if profile else None,
        "events": events,
    }
