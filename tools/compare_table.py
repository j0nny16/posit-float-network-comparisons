#!/usr/bin/env python3
"""Table of many runs of build/compare whose output was kept in files, as tools/once.sh does: means over the seeds.
    compare_table.py <file> [<file> ...]      the seed is the last number in the name: ..._11.txt
"against float32" is the mean of the differences with the same seed. "close": at most 0.5 worse than that. "learns": clearly better
than guessing, which is 10 % for the classifier and ResNet-20, and for the others an image of the mean grey. "best on the way" is the mean of the
best epochs. "breaks down": that one learns, and at least one seed ends no better than guessing, or more than 5 below its best epoch."""
import re, statistics as st, sys
from collections import defaultdict

GUESS = {("classify", "MNIST"): 10.0, ("classify", "FashionMNIST"): 10.0, ("resnet", "CIFAR10"): 10.0}
def psnr_of_constant(dataset):
    try:
        with open(__file__.rsplit("/", 2)[0] + "/data/%s/t10k-images-idx3-ubyte" % dataset, "rb") as f: pixels = f.read()[16:]
    except (OSError, IndexError): return None
    count = [0] * 256
    for value in range(256): count[value] = pixels.count(value)
    n = sum(count); mean = sum(v * c for v, c in enumerate(count)) / n / 255
    from math import log10
    return -10 * log10(sum(c * (v / 255 - mean) ** 2 for v, c in enumerate(count)) / n)

runs = defaultdict(dict)
for name in sys.argv[1:]:
    text = open(name).read()
    head, seed = re.search(r"^(\w+) with (\S+) on (\w+), loss scale", text, re.M), re.search(r"_(\d+)\.[^.]*$", name)
    ends = re.findall(r"^epoch +(\d+) .*(?:accuracy|PSNR) (\S+)", text, re.M)
    if not (head and seed and ends): print("skipped, not a complete run:", name, file=sys.stderr); continue
    runs[head[1], head[3]][head[2], seed[1]] = (int(ends[-1][0]), float(ends[-1][1]), max([float(s) for e, s in ends if int(e) > 0] or [float(ends[-1][1])]))
for (net, dataset), of in sorted(runs.items()):
    guess = GUESS.get((net, dataset)) or psnr_of_constant(dataset)
    unit = "accuracy %" if net in ("classify", "resnet") else "PSNR dB"
    print("\n### %s, %s, %s epochs%s\n\n| type | %s | against float32 | smallest, largest | best on the way | seeds | |\n|---|--:|--:|--:|--:|--:|---|" %
          (net, dataset, "/".join(sorted({str(e) for e, _, _ in of.values()})), ", guessing: %.1f" % guess if guess else "", unit))
    kinds, bests = defaultdict(dict), defaultdict(dict)
    for (kind, seed), (_, score, best) in of.items(): kinds[kind][seed], bests[kind][seed] = score, best
    base = kinds.get("float32", {})
    for kind, scores in sorted(kinds.items(), key=lambda k: -st.mean(k[1].values())):
        d = [s - base[seed] for seed, s in scores.items() if seed in base]
        mean = st.mean(scores.values())
        # "clearly": a tenth of the way from guessing to float32
        limit = guess + 0.1 * (st.mean(base.values()) - guess) if guess is not None and base else None
        learns = limit is not None and mean > limit
        best = st.mean(bests[kind].values())
        broken = limit is not None and best > limit and any(s <= limit or bests[kind][seed] - s > 5 for seed, s in scores.items())
        word = "breaks down" if broken else "close" if d and st.mean(d) >= -0.5 else "learns" if learns else "no better than guessing" if guess is not None and base else ""
        print("| %s | %.2f | %s | %s | %.2f | %d | %s |" % (kind, mean, "%+.2f" % st.mean(d) if d else "", "%+.2f, %+.2f" % (min(d), max(d)) if d else "", best, len(scores), word))
