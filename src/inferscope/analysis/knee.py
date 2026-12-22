"""Find the 'knee' of a cost/quality trade-off.

Each point is (memory, quality_loss); lower is better on BOTH axes. The knee is the point
that gives the biggest saving for the least loss. Method (the chord-distance idea behind
the Kneedle algorithm):

1. Rescale both axes to [0, 1] so units don't matter.
2. Draw a straight line (chord) between the lowest-memory point and the highest-memory point.
3. The knee is the point furthest BELOW that line, i.e. where the real curve beats a plain
   linear trade-off by the most.

If no point is below the chord, there is no knee: you pay for memory savings at least
linearly, so the answer is "no clear sweet spot".
"""

from __future__ import annotations


def find_knee(points: list[tuple[float, float]]) -> int | None:
    """Return the index (into `points`) of the knee, or None if there isn't one."""
    if len(points) < 3:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    if x_max == x_min or y_max == y_min:
        return None
    nx = [(x - x_min) / (x_max - x_min) for x in xs]
    ny = [(y - y_min) / (y_max - y_min) for y in ys]

    a = min(range(len(points)), key=lambda i: nx[i])  # cheapest end of the chord
    b = max(range(len(points)), key=lambda i: nx[i])  # most expensive end
    dx = nx[b] - nx[a]  # always 1.0 after rescaling
    slope = (ny[b] - ny[a]) / dx
    norm = (dx**2 + (ny[b] - ny[a]) ** 2) ** 0.5

    best, best_dist = None, 1e-9  # must be strictly below the chord
    for i in range(len(points)):
        if i in (a, b):
            continue
        y_on_chord = ny[a] + slope * (nx[i] - nx[a])
        dist = (y_on_chord - ny[i]) * dx / norm  # perpendicular distance, + = below chord
        if dist > best_dist:
            best, best_dist = i, dist
    return best
