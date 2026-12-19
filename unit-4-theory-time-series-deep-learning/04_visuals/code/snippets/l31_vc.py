from itertools import product
def interval_labels(points):        # all labellings a range [a, b] makes
    ends = [p - 0.5 for p in points] + [points[-1] + 0.5]
    return {tuple(int(a <= p <= b) for p in points)
            for a in ends for b in ends}
for pts in ([2, 5], [2, 5, 8]):
    got = interval_labels(pts)
    print(len(pts), "points:", len(got), "of", 2 ** len(pts),
          "labellings")
every = set(product([0, 1], repeat=3))
print("missing:", every - interval_labels([2, 5, 8]))
