"""Pre-registered representation layers for issue #20."""

DEPTH_FRACTIONS = (0.25, 0.50, 0.75, 0.90)


def default_layers(count: int) -> list[int]:
    """Zero-based block indices, with a later block available for question use."""
    if count < 2:
        raise ValueError("State swaps need at least two transformer blocks")
    return sorted({min(count - 2, max(0, round(count * fraction) - 1))
                   for fraction in DEPTH_FRACTIONS})


def primary_layer(count: int) -> int:
    """The 90%-depth block used for both auxiliary loss and primary swap."""
    return min(count - 2, max(0, round(count * DEPTH_FRACTIONS[-1]) - 1))
