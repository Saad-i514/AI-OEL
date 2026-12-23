import csv
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev
from timeit import timeit

import numpy as np

from engine import STAMP, DEMO, City, adversary, expression, features, plan, simulate


def save(name, rows):
    path = Path("results") / f"{name}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=[*rows[0], "Team"])
        writer.writeheader()
        writer.writerows(dict(row, Team=STAMP) for row in rows)


def interval(values):
    center = mean(values)
    margin = 2.045 * stdev(values) / len(values)**.5
    return center, center-margin, center+margin


def wilson(wins, n):
    p = wins/n
    z = 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    margin = z*(p*(1-p)/n+z*z/(4*n*n))**.5/(1+z*z/n)
    return p, max(0, center-margin), min(1, center+margin)


def main():
    seed = int("534701534659508313")
    rng = Random(seed)
    heuristics = {name: expression(formula, {"nearest", "tree", "farthest", "remaining"})
                  for name, formula in {"Default": "nearest + tree", "Nearest": "nearest",
                                       "Farthest": "farthest", "Weighted": "4 * (nearest + tree)"}.items()}
    city = City.parse(DEMO, 1, 3, 2)
    start = (city.start, 0, -1)
    weights = [3, -1, 1, .5]
    grid = np.array([list(row) for row in city.rows])
    tiled = np.tile(grid, (32, 32))

    def vector():
        return np.select([tiled == "#", tiled == "m", tiled == "t"], [np.inf, 3, 2], default=1)

    def loop():
        costs = {"#": np.inf, "m": 3, "t": 2}
        return np.array([[costs.get(cell, 1) for cell in row] for row in tiled])

    assert np.array_equal(vector(), loop())
    vector_seconds = timeit(vector, number=10)/10
    loop_seconds = timeit(loop, number=10)/10
    save("cost_map", [dict(vector_ms=1000*vector_seconds, loop_ms=1000*loop_seconds,
                           speedup=loop_seconds/vector_seconds)])

    rows = []
    for depth in range(2, 7):
        _, reference, plain = adversary(city, city.start, city.rival, city.stops, depth,
                                         weights, False, "Chaser", True)
        _, score, pruned = adversary(city, city.start, city.rival, city.stops, depth,
                                     weights, True, "Chaser", True)
        assert score == reference
        rows.append(dict(depth=depth, minimax=plain, alpha_beta=pruned,
                         saved_percent=100*(1-pruned/plain)))
    save("rival_pruning", rows)

    routes, games, summaries = [], [], []
    scenarios = []
    for _ in range(30):
        mud = rng.randint(2, 8)
        layout = "".join(city.rows)
        candidates = [i for i, symbol in enumerate(layout) if symbol in ".mD"]
        stops = set(rng.sample(candidates, 4))
        layout = "".join("D" if i in stops else "." if symbol == "D" else symbol
                         for i, symbol in enumerate(layout))
        width = len(city.rows[0])
        layout = "\n".join(layout[i:i+width] for i in range(0, len(layout), width))
        scenarios.append((City.parse(layout, 1, mud, 2), rng.randrange(2**32)))
    for scenario, (world, game_seed) in enumerate(scenarios, 1):
        initial = (world.start, 0, -1)
        oracle = plan(world, initial, 1, "UCS", heuristics["Default"])
        assert oracle["cost"] is not None
        for label, heuristic in heuristics.items():
            result = plan(world, initial, 1, "A*", heuristic)
            assert result["cost"] is not None
            gap = result["cost"] - oracle["cost"]
            if label != "Weighted":
                assert gap == 0
            routes.append(dict(scenario=scenario, seed=game_seed, heuristic=label, gap=gap,
                               **{key: value for key, value in result.items() if key != "route"}))
        for slip in (0, .15):
            history, outcome, cost, slips, replans = simulate(
                world, initial, 1, "A*", heuristics["Default"], True, 40, 30000,
                slip, game_seed, "Chaser", 3, weights, True, 100)
            games.append(dict(scenario=scenario, seed=game_seed, slip=slip, outcome=outcome,
                              cost=cost, slips=slips, replans=replans, last_event=history[-1][2]))
    save("routes", routes)
    save("games", games)

    for label, metric in product(heuristics, ("cost", "expanded", "peak", "ms", "gap")):
        center, lower, upper = interval([row[metric] for row in routes if row["heuristic"] == label])
        summaries.append(dict(configuration=label, metric=metric, mean=center, lower95=lower, upper95=upper))
    for slip, outcome in product((0, .15), ("Win", "Draw", "Loss")):
        subset = [row for row in games if row["slip"] == slip]
        center, lower, upper = wilson(sum(row["outcome"] == outcome for row in subset), len(subset))
        summaries.append(dict(configuration=f"slip={slip}", metric=outcome, mean=center,
                              lower95=lower, upper95=upper))
    save("summary", summaries)

    violations = edges = 0
    for y, row in enumerate(city.rows):
        for x, symbol in enumerate(row):
            if symbol == "#":
                continue
            for mask in range(city.goal + 1):
                state = ((x, y), mask, -1)
                for point in city.neighbors(state[0]):
                    target = city.enter(state, point)
                    cost = city.costs.get(city.rows[point[1]][point[0]], 1)
                    h = heuristics["Default"]
                    violations += h(features(city, state, 1)) > cost + h(features(city, target, 1))
                    edges += 1
    save("consistency", [dict(edges=edges, violations=violations)])
    print(f"{STAMP}\nWrote demo experiment CSVs under results/.")


if __name__ == "__main__":
    main()
