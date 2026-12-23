"""
Shared constants for the ECM coordination server.

This module centralizes configuration constants used across multiple modules
to avoid duplication and ensure consistency.
"""

from typing import List, Tuple

# Work assignment statuses that indicate active/in-progress work.
# Used across query helpers, services, and route handlers to filter
# for assignments that should block new work or count as "active".
ACTIVE_WORK_STATUSES = ['assigned', 'claimed', 'running']

# Residue statuses that mean stage 2 is still outstanding: the file is waiting
# for a consumer, or one is processing it. Blocks new work on the composite
# (/ecm-work, /p1-work) and marks the residue as still in play.
PENDING_RESIDUE_STATUSES = ['available', 'claimed']

# Column limits, checked on input so a value that cannot be stored gets a 422
# instead of failing in the database as a 500.
MAX_CLIENT_ID_LEN = 255  # client_id and claimed_by are VARCHAR(255)
MAX_INT4 = 2**31 - 1     # INTEGER columns, such as curve counts

# /p1-work's default claim: one assignment is one sweep, whatever its B1
DEFAULT_P1_CLAIM_TIMEOUT_DAYS = 1

# Shared by ECM work assignments and stage-2 residue claims.
# Ascending (minimum B1, default claim hours). Explicit API overrides remain
# exact durations; these tiers apply only when the client omits a timeout.
ECM_CLAIM_TIMEOUT_TIERS = (
    (0, 24),
    (850_000_000, 48),
    (2_900_000_000, 120),
)
MAX_RESIDUE_CLAIM_TIMEOUT_HOURS = 14 * 24
# Explicit client timeouts for /ecm-work and /p1-work: the same ceiling.
# Below 1, an assignment is created already expired: the per-client quota
# ignores it while the busy filter still skips its composite.
MAX_WORK_TIMEOUT_DAYS = MAX_RESIDUE_CLAIM_TIMEOUT_HOURS // 24
# Admin reservations for external work. NFS claims run for months
# (opn-tracker: up to 90 days, extendable 30 at a time), so ten years only
# guards the date arithmetic.
MAX_RESERVATION_HOURS = 10 * 365 * 24
RESIDUE_CLAIM_TIMEOUT_DESCRIPTION = (
    f"Hours until claim expires. Default {ECM_CLAIM_TIMEOUT_TIERS[0][1]}h; "
    + "; ".join(
        f"{hours}h for B1 >= {min_b1:,}"
        for min_b1, hours in ECM_CLAIM_TIMEOUT_TIERS[1:]
    )
    + ". Explicit overrides are honored."
)
ECM_WORK_TIMEOUT_DESCRIPTION = (
    f"Days until assignment expires. Default {ECM_CLAIM_TIMEOUT_TIERS[0][1] // 24}; "
    + "; ".join(
        f"{hours // 24} days for B1 >= {min_b1:,}"
        for min_b1, hours in ECM_CLAIM_TIMEOUT_TIERS[1:]
    )
    + ". Explicit overrides are honored."
)


def default_ecm_claim_timeout_hours(b1: int) -> int:
    """Choose the same B1-based claim duration for either stage of ECM."""
    for min_b1, hours in reversed(ECM_CLAIM_TIMEOUT_TIERS):
        if b1 >= min_b1:
            return hours
    return ECM_CLAIM_TIMEOUT_TIERS[0][1]


# Optimal B1 values for each t-level (Zimmermann's table)
# Format: (t_level, optimal_b1)
# Used by /p1-work for PM1/PP1 B1 values, and by /ecm-work for the B1 a
# client starts at (get_next_step_b1)
OPTIMAL_B1_TABLE: List[Tuple[int, int]] = [
    (20, 11000),
    (25, 50000),
    (30, 250000),
    (35, 1000000),
    (40, 3000000),
    (45, 11000000),
    (50, 43000000),
    (55, 110000000),
    (60, 260000000),
    (65, 850000000),
    (70, 2900000000),
    (75, 7600000000),
    (80, 25000000000),
]


# Lowest B1 the client's one-batch modes (--stage1-only, --one-batch) pick on
# their own: MIN_BATCH_B1 in client/lib/ecm_math.py.
MIN_BATCH_B1 = 250_000


def get_next_step_b1(current_t_level: float, min_b1: int = 0) -> int:
    """
    B1 a client without --b1 starts at: the B1 for the next whole t-level
    above current (t60.4 -> t61 -> the t65 row, 850e6), at least min_b1.
    Matches the first step of the client's t-level climb (run_tlevel_v2: the
    next multiple of 5) and, with min_b1=MIN_BATCH_B1, its one-batch modes
    (b1_for_current_tlevel()).
    """
    target_for_b1 = max(20, int(current_t_level) + 1)
    for t_level, b1 in OPTIMAL_B1_TABLE:
        if target_for_b1 <= t_level:
            return max(min_b1, b1)
    return max(min_b1, OPTIMAL_B1_TABLE[-1][1])


def get_b1_above_tlevel(target_t_level: float) -> int:
    """
    Get B1 one step above the target t-level for PM1/PP1 sweeps.

    Finds the smallest entry in OPTIMAL_B1_TABLE where t_level >= target_t_level,
    then returns the B1 of the next entry (one step above). This ensures PM1/PP1
    runs at a B1 slightly beyond what ECM has already covered.

    Args:
        target_t_level: The composite's target t-level

    Returns:
        B1 value one step above the target t-level

    Example:
        >>> get_b1_above_tlevel(48)  # Next >= 48 is t50 (B1=43M), one above = t55
        110000000
        >>> get_b1_above_tlevel(55)  # Next >= 55 is t55 (B1=110M), one above = t60
        260000000
    """
    for i, (t_level, b1) in enumerate(OPTIMAL_B1_TABLE):
        if target_t_level <= t_level:
            if i + 1 < len(OPTIMAL_B1_TABLE):
                return OPTIMAL_B1_TABLE[i + 1][1]
            return b1
    return OPTIMAL_B1_TABLE[-1][1]
