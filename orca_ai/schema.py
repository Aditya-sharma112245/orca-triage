"""Strict JSON schema validation for raw model triage outputs."""
import json
import math

TIERS = ("Low", "Medium", "High", "Critical")
TIER_INDEX = {t: i for i, t in enumerate(TIERS)}
MODEL_FLAGS = frozenset({"needs_review"})
SYSTEM_FLAGS = frozenset({"triage_failed", "clinical_language_removed", "served_by_fallback"})
ALLOWED_FLAGS = MODEL_FLAGS | SYSTEM_FLAGS
REQUIRED_KEYS = ("urgency_tier", "recommended_next_steps", "flags", "confidence")


def validate_model_output(raw_text: str) -> tuple[dict | None, list[str]]:
    """Return (clean_record, errors). clean_record is None when errors is non-empty."""
    if not isinstance(raw_text, str):
        return (None, ["not valid JSON"])
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return (None, ["not valid JSON"])

    if not isinstance(data, dict):
        return (None, ["top-level value must be a JSON object"])

    errors: list[str] = []
    for key in REQUIRED_KEYS:
        if key not in data:
            errors.append(f"missing key: {key}")

    if "urgency_tier" in data:
        tier = data["urgency_tier"]
        if not isinstance(tier, str) or tier not in TIERS:
            errors.append("urgency_tier must be one of Low, Medium, High, Critical (exact case)")

    clean_steps: list[str] = []
    if "recommended_next_steps" in data:
        steps = data["recommended_next_steps"]
        if not isinstance(steps, list) or len(steps) == 0:
            errors.append("recommended_next_steps must be a non-empty list")
        else:
            for i, item in enumerate(steps):
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"recommended_next_steps[{i}] must be a non-empty string")
                else:
                    clean_steps.append(item.strip())

    clean_flags: list[str] = []
    if "flags" in data:
        flags = data["flags"]
        if not isinstance(flags, list):
            errors.append("flags must be a list")
        else:
            seen_flags: set[str] = set()
            for i, item in enumerate(flags):
                if not isinstance(item, str):
                    errors.append(f"flags[{i}] must be a string")
                elif item not in MODEL_FLAGS:
                    errors.append(f"flags[{i}] not allowed: {item}")
                elif item not in seen_flags:
                    seen_flags.add(item)
                    clean_flags.append(item)

    if "confidence" in data:
        conf = data["confidence"]
        if isinstance(conf, bool):
            errors.append("confidence must be a number, not a boolean")
        elif not isinstance(conf, (int, float)):
            errors.append("confidence must be a number")
        elif not math.isfinite(conf):
            errors.append("confidence must be a finite number")
        elif not (0 <= conf <= 1):
            errors.append("confidence must be between 0 and 1")

    if errors:
        return (None, errors)

    raw_review = data.get("requires_human_review")
    model_review = raw_review if isinstance(raw_review, bool) else False

    clean = {
        "urgency_tier": data["urgency_tier"],
        "recommended_next_steps": clean_steps,
        "flags": clean_flags,
        "confidence": 0.0 + float(data["confidence"]),
        "model_review": model_review,
    }
    return (clean, [])
