"""One parent-owned paired run per frozen top-k cell. No standalone runner."""
from dataclasses import dataclass, asdict
from math import ceil
from random import Random

FIXED = (16, 32)
POP = 'pop'
PLANE = {16: 'bal128', 32: 'bal256'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bits(q):
    data = memoryview(q).cast('B')
    require(len(data) == 256, 'expected contiguous 2048-bit row')
    return int.from_bytes(data, 'little').bit_count()


@dataclass(frozen=True)
class Rule:
    constant: int
    cut: int
    low: int
    high: int

    def choose(self, q):
        return self.low if bits(q) <= self.cut else self.high


def fit(dev):
    # (query popcount, sum ns at 16, sum ns at 32); equal reps throughout.
    ordered = sorted(dev)
    total = [sum(row[i] for row in ordered) for i in (1, 2)]
    best = int(total[1] < total[0])
    w = FIXED[best]
    cost, rule = total[best], Rule(w, 2048, w, w)
    left = [0, 0]
    for i, (pc, a, b) in enumerate(ordered, 1):
        left[0] += a
        left[1] += b
        if i < 8 or len(ordered)-i < 8 or ordered[i][0] == pc:
            continue
        for l, r in ((0, 1), (1, 0)):
            candidate = left[l] + total[r] - left[r]
            if candidate < cost:
                cost, rule = candidate, Rule(w, pc, FIXED[l], FIXED[r])
    return rule


def engines(ar, q, prepare, k, threads, fb, rule=None):
    """Register in the baseline's timed engine map, NOT in a second pass."""
    def search(w):
        first = PLANE[w]
        qc = prepare(q, first, 'bal512')
        return ar.topk2(q, qc, k, threads, first, 'bal512', 0, 0, fb)
    jobs = {w: (lambda w=w: search(w)) for w in FIXED}
    if rule is not None:
        jobs[POP] = lambda: search(rule.choose(q))
    return jobs


def summarize(model, calibration_ns, times, groups, setup, peak, index):
    """Synthetic holdout only. The common harness owns split, freeze and exact checks."""
    rows = 262144
    n = len(groups)
    require(n > 0 and n % 128 == 0, 'expected 128 queries x equal reps')
    require(type(calibration_ns) is int and calibration_ns > 0, 'missing calibration')
    require(type(peak) is int and peak > 0, 'missing peak RSS bytes')
    metrics = {}
    for name in (*FIXED, POP):
        sample = times[name]
        require(len(sample) == n and all(type(t) is int and t > 0 for t in sample),
                'unpaired or invalid timers')
        planes = rows * (112 if name == POP else name + 64)
        require(type(setup[name]) is int and setup[name] >= 0 and
                type(index[name]) is int and index[name] >= rows*256 + planes,
                'missing setup/index accounting')
        metrics[name] = dict(sum_ns=sum(sample), p95_ns=sorted(sample)[ceil(.95*n)-1],
                             plane_bytes=planes, index_bytes=index[name], setup_ns=setup[name])
    metrics['constant'] = dict(metrics[model.constant])  # same bound job, no retiming
    for name, m in metrics.items():
        overhead = m['setup_ns'] + (0 if name in FIXED else calibration_ns)
        m.update(all_in_ns=m['sum_ns'] + overhead, amortized_ns_call=(m['sum_ns']+overhead)/n)

    paired = {}
    for j, group in enumerate(groups):
        require(isinstance(group, str) and group.strip(), 'missing group')
        block = paired.setdefault(group, [0, 0, 0])
        block[2] += 1
        for i, w in enumerate(FIXED):
            block[i] += times[w][j] - times[POP][j]
    blocks = list(paired.values())
    require(len(blocks) == 32 and all(b[2] == n//32 for b in blocks), 'incomplete groups')

    def advantage(sample):
        return min((sum(x[i] for x in sample) + setup[w]-setup[POP]-calibration_ns)/n
                   for i,w in enumerate(FIXED))

    rng = Random(1007)
    draws = sorted(advantage(rng.choices(blocks, k=32)) for _ in range(2000))
    lower, upper = draws[49], draws[1949]
    better = all(metrics[POP]['all_in_ns'] < metrics[w]['all_in_ns'] and
                 metrics[POP]['sum_ns'] < metrics[w]['sum_ns'] and
                 metrics[POP]['p95_ns'] <= metrics[w]['p95_ns'] for w in FIXED)

    # Strictly recover upfront cost at the observed mean saving per call.
    def recover(w, cost):
        saving = metrics[w]['sum_ns'] - metrics[POP]['sum_ns']
        return None if saving <= 0 else max(1, cost*n//saving + 1)

    best = min(FIXED, key=lambda w: metrics[w]['sum_ns'])
    both = [recover(w, calibration_ns + setup[POP]-setup[w]) for w in FIXED]
    return dict(rule=asdict(model), calibration_ns=calibration_ns, calls_per_arm=n,
                blind_groups=len(blocks), shared_peak_rss_bytes=peak,
                metrics={str(k): v for k,v in metrics.items()},
                best_fixed_wall_bytes=best, calibration_break_even_calls=recover(best, calibration_ns),
                all_in_break_even_calls=None if None in both else max(both),
                net_saved_ns_call=advantage(blocks), group_lower_ns_call=lower,
                group_upper_ns_call=upper, survival='unavailable: no post-fill continuation',
                decision='benefit' if better and lower > 0 else 'not demonstrated')
