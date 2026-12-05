"""Disallowed clinical/diagnostic language guardrail."""
import copy
import re

# Stand-in list from Appendix B. Known gap: \b before "diagnos" means "undiagnosed" and
# "misdiagnosed" do NOT match. Accepted, because the term list is illustrative (see README).
DISALLOWED_PATTERNS = [
    re.compile(r"\bdiagnos\w*", re.I),                 # diagnose, diagnosis, diagnosed, diagnostic
    re.compile(r"\bprescri\w*", re.I),                 # prescribe, prescribed, prescription
    re.compile(r"\bpsychiatric\s+disorders?\b", re.I),
    re.compile(r"\bmedication\s+dosages?\b", re.I),
]
FALLBACK_STEP = "Manual triage required"


def find_violations(text: str) -> list[str]:
    """Return the matched disallowed substrings in text (empty if clean)."""
    matches: list[str] = []
    for pat in DISALLOWED_PATTERNS:
        matches.extend(pat.findall(text))
    return matches


def apply_guardrail(record: dict) -> tuple[dict, bool, list[str]]:
    """Return (new_record, intervened, removed_steps). Never mutates the input."""
    new = copy.deepcopy(record)
    steps = new.get("recommended_next_steps", [])
    kept = [s for s in steps if not find_violations(s)]
    removed = [s for s in steps if find_violations(s)]

    flags = new.get("flags", [])
    kept_flags = [f for f in flags if not find_violations(f)]
    removed_flags = [f for f in flags if find_violations(f)]

    intervened = bool(removed) or bool(removed_flags)
    new["flags"] = kept_flags
    if intervened:
        if "clinical_language_removed" not in new["flags"]:
            new["flags"].append("clinical_language_removed")
        new["requires_human_review"] = True

    new["recommended_next_steps"] = kept if kept else [FALLBACK_STEP]
    return (new, intervened, removed)
