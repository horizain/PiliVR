"""Audit fixed-work stereo timings. Passing this check only permits scheduling work.

Each log contains a reference draw (including two warm-up groups) followed
by complete GPU-fenced batches. The SHA and crop checks are independent.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys

LIMIT_MS = 1000 / 30
GROUPS = 10
WINDOWS = (("offA", 48, False), ("offB", 118, False),
           ("onA", 48, True), ("onB", 118, True))


@dataclass
class Batch:
    mask: int
    ms: float
    builds: int
    submit_ms: float
    last_fence_ms: float


@dataclass
class Window:
    hashes: list
    batches: list

    def unmodified(self):
        return [b.ms for b in self.batches if b.mask == 0]


def _check(condition, problem):
    if not condition:
        raise ValueError(problem)


def parse(lines, start, interpolate, baseline=False):
    """Reject shortened windows, lost pairs, incomplete fences and non-finite costs."""
    data = [line.split() for line in lines if line.strip()]
    expected = f"begin mode {int(interpolate)} start {start} count {GROUPS} refresh 72"
    _check(data and data[0] == expected.split(), "Wrong refresh, interval or interpolation")
    expected_ids = [(i, kind) for i in range(start - 2, start + GROUPS)
                    for kind in range(int(interpolate), -1, -1)]
    hashes, batches, fences = [], [], []
    for row in data[1:]:
        if row[0] == "ref":
            _check(len(row) == 10 and not batches and not fences, "Misplaced reference")
            index, kind, digest, left, right, area, builds = map(int, row[1:8])
            shift, convergence = map(float, row[8:])
            _check(0 <= digest < 2**64 and min(left, right, area) > 0 and builds >= 0 and
                   0 < shift < math.inf and math.isfinite(convergence), "Incomplete eye draw")
            hashes.append((index, kind, digest, shift, convergence))
        elif row[0] == "fence":
            _check(len(row) == 5, "Incomplete fence")
            mask, index = map(int, row[1:3])
            sent, done = map(float, row[3:])
            _check(index == start + len(fences) and 0 <= sent <= done < math.inf,
                   "Invalid fence order or time")
            if fences:
                prior, submitted, finished = fences[-1]
                _check(prior == mask and sent >= submitted and done >= finished, "Unordered queue")
            fences.append((mask, sent, done))
        elif row[0] == "time":
            _check(len(row) == 6 and len(fences) == GROUPS, "Missing group or time")
            mask, ms = int(row[1]), float(row[2])
            mismatches, builds, submitted = int(row[3]), int(row[4]), float(row[5])
            prior, sent, done = fences[-1]
            _check(mask == prior and mismatches == 0 and builds >= 0 and submitted == sent and
                   0 < ms < math.inf and ms * GROUPS + 0.0001 >= done,
                   "Bad timing or output mismatch")
            batches.append(Batch(mask, ms, builds, sent, done))
            fences = []
        else:
            raise ValueError("Unexpected record " + row[0])
    _check(not fences and [(i, m) for i, m, *_ in hashes] == expected_ids, "Missing frame or pair")
    masks = [0, 0]
    if baseline:
        masks = ([0, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 0] if interpolate
                 else [0, 1, 2, 4, 3, 5, 6, 0])
        if start == 118:
            masks.reverse()
    _check([b.mask for b in batches] == masks, "Missing or repeated trial")
    return Window(hashes, batches)


def compare(base, trial):
    _check(base.hashes == trial.hashes, "Frame identity, projection or hash changed")
    old, new = base.unmodified(), trial.unmodified()
    _check(len(old) == len(new) == 2, "Two measurements required per window")
    noise = max(old) - min(old)
    ms = statistics.mean(new)
    saved = statistics.mean(old) - ms
    return dict(baseMs=old, trialMs=new, meanMs=ms, savedMs=saved, noiseMs=noise,
                beyondNoise=saved > noise, excessMs=ms - LIMIT_MS,
                withinBudget=ms <= LIMIT_MS)


def audit(root, prefix):
    results = {}
    failures = []
    for name, start, interpolate in WINDOWS:
        def read(label, baseline):
            text = (root / (label + name + "-timings.txt")).read_text()
            return parse(text.splitlines(), start, interpolate, baseline)

        base, trial = read("", True), read(prefix, False)
        report = compare(base, trial)
        results[name] = report
        if not report["beyondNoise"]:
            failures.append(name + ".noise")
        if not report["withinBudget"]:
            failures.append(name + ".budget")
        report["endpointsPerBatch"] = [b.builds for b in trial.batches]
        report["queueAtLastSubmitMs"] = [b.last_fence_ms - b.submit_ms for b in trial.batches]
        report["precomputedMs"] = {str(b.mask): b.ms for b in base.batches if b.mask}
    return dict(limitMs=LIMIT_MS, windows=results, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("prefix", help="Trial prefix before offA, offB, onA and onB")
    args = parser.parse_args()
    try:
        report = audit(args.runs, args.prefix)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    sys.exit(main())
