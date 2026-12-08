"""S4: Dr. GRPO scalar aggregation using a fixed maximum length."""

import math


def dr_grpo_loss(per_token, mask, max_len=128):
    """Sum masked token losses / (batch size * fixed maximum completion length).

    Same surrogate as GRPO, but no per-completion length normalization.
    This exercise isolates aggregation; production Dr. GRPO also changes
    reward normalization, so this function alone is not a complete trainer.
    """
    if (type(max_len) is not int or max_len < 1 or not isinstance(per_token, list)
            or not isinstance(mask, list) or len(per_token) != len(mask)):
        raise ValueError("Invalid fixed length or batch shape")
    total = 0.0
    for values, flags in zip(per_token, mask):
        if (not isinstance(values, list) or not isinstance(flags, list)
                or len(values) != len(flags) or len(values) > max_len
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or any(type(m) is not int or m not in (0, 1) for m in flags)):
            raise ValueError("Invalid token losses or mask")
        total += sum(v for v, m in zip(values, flags) if m)
    return total / (len(per_token) * max_len) if per_token else 0.0
