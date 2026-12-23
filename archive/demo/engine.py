from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from collections import deque
from time import perf_counter
import ast
import math
import operator
from random import Random

STAMP = "Tooba Akram · 534701  |  Abeeha Noor · 534659  |  Muhammad Saad bin Mazhar · 508313"
ALGORITHMS = ["A*", "UCS", "BFS", "DFS", "DLS", "IDS", "Greedy"]
DEMO = """S..m....D
.#.m.#...
...m...#.
.##..D...
..D...m.R
...#..m..
D.....m.."""
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def expression(source, names):
    """Compile classroom arithmetic without executing Python code."""
    if len(source) > 200:
        raise ValueError("Use at most 200 characters.")

    def compile_node(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
            return lambda values: value
        if isinstance(node, ast.Name) and node.id in names:
            return lambda values: values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = compile_node(node.left), compile_node(node.right)
            operation = OPS[type(node.op)]
            return lambda values: operation(left(values), right(values))
        if isinstance(node, ast.UnaryOp) and type(node.op) is ast.USub:
            operand = compile_node(node.operand)
            return lambda values: -operand(values)
        raise ValueError("Use numbers, listed variables, parentheses and + − * /.")

    return compile_node(ast.parse(source, mode="eval").body)


@dataclass
class City:
    rows: tuple
    costs: dict
    start: tuple
    rival: tuple
    stops: tuple

    @classmethod
    def parse(cls, source, road, mud, toll):
        rows = tuple(source.strip().splitlines())
        if not rows or not 1 <= len(rows) <= 40 or not 1 <= len(rows[0]) <= 40:
            raise ValueError("Use a rectangular map up to 40 × 40.")
        points = {symbol: [] for symbol in "SDR"}
        for y, row in enumerate(rows):
            if len(row) != len(rows[0]) or set(row) - set(".#mtSDR^v<>"):
                raise ValueError("Rows must have equal length and use only the listed map symbols.")
            for x, symbol in enumerate(row):
                if symbol in points:
                    points[symbol].append((x, y))
        if len(points["S"]) != 1 or len(points["R"]) != 1 or not 1 <= len(points["D"]) <= 8:
            raise ValueError("Place one S, one R and between one and eight D cells.")
        return cls(rows, {"m": mud, "t": toll}, points["S"][0], points["R"][0], tuple(points["D"]))

    def neighbors(self, position, one_way=True):
        x, y = position
        directions = {"^": (0, -1), "v": (0, 1), "<": (-1, 0), ">": (1, 0)}
        arrow = directions.get(self.rows[y][x]) if one_way else None
        for dx, dy in (arrow,) if arrow else directions.values():
            nx, ny = x + dx, y + dy
            if 0 <= ny < len(self.rows) and 0 <= nx < len(self.rows[0]):
                if self.rows[ny][nx] != "#":
                    yield nx, ny

    def enter(self, state, position):
        _, delivered, budget = state
        x, y = position
        symbol = self.rows[y][x]
        if symbol == "t" and budget == 0:
            return None
        if position in self.stops:
            delivered |= 1 << self.stops.index(position)
        return position, delivered, budget - int(symbol == "t" and budget > 0)

    @property
    def goal(self):
        return (1 << len(self.stops)) - 1


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def features(city, state, road):
    point, mask, _ = state
    remaining = [stop for i, stop in enumerate(city.stops) if not mask & (1 << i)]
    if not remaining:
        return dict(nearest=0, farthest=0, tree=0, remaining=0)
    distances = [distance(point, stop) for stop in remaining]
    tree = 0
    attached = [remaining.pop()]
    while remaining:
        edge, node = min((distance(a, b), b) for a in attached for b in remaining)
        tree += edge
        attached.append(node)
        remaining.remove(node)
    cost = min(road, *city.costs.values())
    return dict(nearest=min(distances)*cost, farthest=max(distances)*cost,
                tree=tree*cost, remaining=len(distances))


def plan(city, start, road, algorithm, heuristic, one_way=True, depth=40, limit=30000,
         avoid=None):
    started = perf_counter()
    expanded = 0
    peak = 1
    hit_limit = False
    found = None

    def successors(state):
        for point in city.neighbors(state[0], one_way):
            if point == avoid:
                continue
            target = city.enter(state, point)
            if target is not None:
                yield target, city.costs.get(city.rows[point[1]][point[0]], road)

    def estimate(state):
        value = heuristic(features(city, state, road))
        if not math.isfinite(value) or value < 0:
            raise ValueError("The heuristic must return a finite, nonnegative value.")
        return value if state[1] != city.goal else 0

    if algorithm in ("DLS", "IDS"):
        for bound in range(depth + 1) if algorithm == "IDS" else (depth,):
            path = [start]
            on_path = {start}
            stack = [(iter(successors(start)), 0)]
            while stack and expanded < limit:
                peak = max(peak, len(stack))
                if path[-1][1] == city.goal:
                    found = (list(path), stack[-1][1])
                    break
                edge = next(stack[-1][0], None) if len(path) <= bound else None
                if edge is None:
                    stack.pop()
                    on_path.remove(path.pop())
                elif edge[0] not in on_path:
                    target, cost = edge
                    path.append(target)
                    on_path.add(target)
                    stack.append((iter(successors(target)), stack[-1][1] + cost))
                    expanded += 1
            if found or expanded >= limit:
                hit_limit = not found
                break
    else:
        serial = count()
        weighted = algorithm in ("A*", "UCS")
        heap = algorithm in ("A*", "UCS", "Greedy")
        root = (start, 0, None)
        frontier = [(0, next(serial), root)] if heap else deque([root])
        best = {start: 0}
        while frontier and expanded < limit:
            peak = max(peak, len(frontier))
            node = heappop(frontier)[2] if heap else (
                frontier.pop() if algorithm == "DFS" else frontier.popleft())
            state, g, parent = node
            if weighted and g != best[state]:
                continue
            if state[1] == city.goal:
                route = []
                while node:
                    route.append(node[0])
                    node = node[2]
                found = (route[::-1], g)
                break
            expanded += 1
            for target, cost in successors(state):
                new_g = g + cost
                if target in best and (not weighted or new_g >= best[target]):
                    continue
                best[target] = new_g
                child = (target, new_g, node)
                if heap:
                    priority = new_g if weighted else 0
                    if algorithm != "UCS":
                        priority += estimate(target)
                    heappush(frontier, (priority, next(serial), child))
                else:
                    frontier.append(child)
        hit_limit = bool(frontier) and not found
    return {"route": found[0] if found else [], "cost": found[1] if found else None,
            "expanded": expanded, "peak": peak, "ms": (perf_counter()-started)*1000,
            "status": "Solved" if found else "Expansion limit" if hit_limit else "No route within search bounds"}


def adversary(city, courier, rival, stops, depth, weights, prune, kind, one_way):
    nodes = 0

    def score(agent, opponent):
        target = min(stops, key=lambda stop: distance(agent, stop))
        gap = distance(agent, opponent)
        pressure = {
            "Chaser": gap,
            "Blocker": distance(opponent, target),
            "Interceptor": distance(opponent, target) + gap / 2,
        }[kind]
        return (weights[0] * pressure + weights[1] * distance(agent, target)
                - weights[2] * distance(opponent, target)
                + weights[3] * len(tuple(city.neighbors(agent, one_way))))

    def visit(agent, opponent, left, rival_turn, alpha, beta):
        nonlocal nodes
        nodes += 1
        if agent == opponent:
            return -1e6, opponent
        if not left:
            return score(agent, opponent), opponent
        current = opponent if rival_turn else agent
        moves = [current, *city.neighbors(current, one_way)]
        if prune:
            moves.sort(key=lambda step: score(agent, step) if rival_turn else score(step, opponent),
                       reverse=not rival_turn)
        best = (math.inf if rival_turn else -math.inf, current)
        for step in moves:
            a, b = (agent, step) if rival_turn else (step, opponent)
            value, _ = visit(a, b, left-1, not rival_turn, alpha, beta)
            if (rival_turn and value < best[0]) or (not rival_turn and value > best[0]):
                best = value, step
            if rival_turn:
                beta = min(beta, best[0])
            else:
                alpha = max(alpha, best[0])
            if prune and beta <= alpha:
                break
        return best

    value, move = visit(courier, rival, depth, True, -math.inf, math.inf)
    return move, value, nodes


def simulate(city, start, road, algorithm, heuristic, one_way, depth, limit,
             slip, seed, rival_kind, rival_depth, weights, prune, turns):
    rng = Random(seed)
    rival = None if rival_kind == "Off" else city.rival
    state = start
    history = [(state, rival, "At depot")]
    route = []
    spent = slips = replans = 0
    outcome = "Draw"
    for _ in range(turns):
        if len(route) < 2 or route[1][0] == rival:
            result = plan(city, state, road, algorithm, heuristic, one_way, depth, limit, rival)
            replans += 1
            route = result["route"]
            if len(route) < 2:
                history.append((state, rival, result["status"]))
                break
        new_state = route[1]
        route = route[1:]
        event = "Followed route"
        if rng.random() < slip:
            alternatives = [city.enter(state, point) for point in city.neighbors(state[0], one_way)
                            if point not in (rival, new_state[0])]
            new_state = rng.choice([state, *(target for target in alternatives if target)])
            route = []
            slips += 1
            event = "Slipped and invalidated route"
        point, delivered, _ = new_state
        if state[0] != point:
            spent += city.costs.get(city.rows[point[1]][point[0]], road)
        state = new_state
        remaining = [stop for i, stop in enumerate(city.stops) if not delivered & (1 << i)]
        if not remaining:
            outcome = "Win"
            history.append((state, rival, "Delivered final parcel"))
            break
        if rival_kind != "Off":
            rival, _, _ = adversary(city, point, rival, remaining, rival_depth,
                                    weights, prune, rival_kind, one_way)
        history.append((state, rival, event))
        if point == rival:
            outcome = "Loss"
            break
    return history, outcome, spent, slips, replans
