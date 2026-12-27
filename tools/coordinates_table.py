#!/usr/bin/env python3
"""Summary of the runs of build/coordinates: coordinates_table.py <file.csv> [<file.csv> ...]

One line for every set of options, over all seeds: the mean and the worst and best final score, the loss, and how many steps
were made. Scores are PSNR in dB for pictures, and errors relative to the solution for equations. For the errors, the mean is
the geometric one, because single runs may differ by powers of ten.
"""
import math
import re
import sys
from collections import defaultdict

groups, open_runs = defaultdict(list), 0
for name in sys.argv[1:]:
    with open(name, encoding="utf-8") as f:
        head = f.readline()
        rows = [line.rstrip("\n").split(",") for line in f][1:]
    if not head.startswith("# ") or not rows or rows[-1][0] != "end":
        open_runs += 1
        continue
    options = dict(re.findall(r"(\w+)=(\S+)", head))
    options.pop("seed")
    roles = options.pop("roles").split("-")
    kind = roles[0] if len(set(roles[:3])) == 1 else "-".join(roles[:3])
    groups[tuple(options.items())].append((kind + (" / " + roles[3] if roles[3] != kind else ""), rows[-1]))

for options, runs in groups.items():
    print("\n" + " ".join(f"{k}={v}" for k, v in options))
    picture = dict(options)["problem"] == "image"
    by_kind = defaultdict(list)
    for kind, end in runs:
        by_kind[kind].append(end)
    lines = []
    for kind, ends in by_kind.items():
        scores, losses = [float(e[4]) for e in ends], [float(e[3]) for e in ends]
        if any(math.isnan(s) for s in scores):
            mean, worst, best = math.nan, math.nan, math.nan
        elif picture:
            mean, worst, best = sum(scores) / len(scores), min(scores), max(scores)
        else:
            mean, worst, best = math.exp(sum(map(math.log, scores)) / len(scores)), max(scores), min(scores)
        loss = math.nan if any(math.isnan(x) or x <= 0 for x in losses) else math.exp(sum(map(math.log, losses)) / len(losses))
        steps, seconds = sum(int(e[1]) for e in ends) / len(ends), sum(float(e[5]) for e in ends) / len(ends)
        lines.append((-math.inf if math.isnan(mean) else mean if picture else -mean, kind, len(ends), mean, worst, best, loss, steps, seconds))
    print(f"{'forward-backward-gradient / optimizer':52} seeds      mean     worst      best      loss  steps  seconds")
    for _, kind, n, *numbers, loss, steps, seconds in sorted(lines, reverse=True):
        print(f"{kind:52} {n:5} " + " ".join(f"{x:9.2f}" if picture else f"{x:9.2e}" for x in numbers) + f" {loss:9.1e} {steps:6.0f} {seconds:8.1f}")
if open_runs:
    print(f"\n{open_runs} runs are not complete")
