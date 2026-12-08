"""S3: strict JSON contract for an integer net inventory."""

import json
from rlvr.verifiers import verify_integer


def verify_json(text, answer, truncated=False):
    """Accept exactly {"net_quantity": integer}; reject duplicate keys and bools."""
    if (not isinstance(text, str) or type(truncated) is not bool or truncated
            or verify_integer(answer, answer) != 1.0):
        return 0.0

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("Non-standard JSON constant: " + value)

    try:
        obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(obj, dict) or set(obj) != {"net_quantity"}:
        return 0.0
    value = obj['net_quantity']
    return float(type(value) is int and str(value) == answer)
