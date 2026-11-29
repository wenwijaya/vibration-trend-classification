"""Step-onset refinement for fast ramps.

When a step arrives as a fast ramp rather than a single jump, the first
clearly elevated reading is still mid-transition, so the bracket
midpoint found by the classifier predates the true departure.  This
module places the onset where the rising edge crosses the level halfway
between the pre-change baseline and the post-change plateau, found by
linear interpolation between the two readings that straddle that level.

Standard library only; no state, no I/O.
"""


def refine_step_onset(times, values, onset, baseline, level):
    """Refine a step onset to the mid-level crossing of its rising edge.

    ``times`` and ``values`` are parallel lists of the active readings,
    ``onset`` is the bracket midpoint from the classifier, ``baseline``
    the pre-change level and ``level`` the post-change plateau.  Returns
    the interpolated crossing time when the edge crosses the midpoint
    level within 2 days after the bracket onset, otherwise ``onset``
    unchanged.
    """
    mid = (baseline + level) / 2.0
    n = len(times)
    for i in range(1, n):
        if times[i] <= onset:
            continue
        if values[i - 1] < mid <= values[i]:
            # Confirm the edge stays up: a lone reading that spikes
            # past the mid level and falls straight back is a glitch,
            # not the step, so skip it and keep looking for a crossing
            # that holds.  When the crossing is the last pair there is
            # no later reading to confirm against, so accept it.
            if i + 1 < n and values[i + 1] < mid:
                continue
            span = values[i] - values[i - 1]
            frac = (mid - values[i - 1]) / span
            cross = times[i - 1] + frac * (times[i] - times[i - 1])
            if onset < cross <= onset + 2.0:
                return cross
            return onset
    return onset
