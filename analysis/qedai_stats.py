"""Statistics for the QEDAI paper (Section "Experimental Evaluation"), from the
paired counts that scripts/compare_runs.py prints for each pair of arms.

For every paired comparison (same problems, arm A = baseline, arm B = QEDAI):
  a = solved by both, b = only by the baseline, c = only by QEDAI, d = neither.
Reports
  * solve rates with Wilson 95% intervals,
  * the paired difference in solve rate (B - A) with Newcombe's hybrid-score
    interval for paired proportions (Newcombe 1998, method 10),
  * the exact two-sided McNemar test (binomial test on the b + c discordant pairs),
  * the conditional odds ratio c / b with an exact Clopper-Pearson interval,
  * Holm-adjusted p-values, with the family-wise error rate controlled within
    each benchmark (miniF2F, LPBench, ProofNet#).
Standard library only:  python analysis/qedai_stats.py

Families: "miniF2F" (version 1, ten tests, with the GLM-4.6 12-round loop), "miniF2F v2"
(the version-2 experiment: self-correction, 8-sample, version-1 and no-feedback baselines),
"ProofNet#" (8-sample, self-correction and no-feedback baselines), "LPBench", "RQ5" (planner-strength study on the 46 miniF2F
problems Kimina's self-correction fails: each planner arm against its planner model
alone, and the Kimi and Claude planner arms against the Qwen planner arm).  "Self-correction" is the prover alone with the
same Lean-feedback revision rounds as the QEDAI arm (QEDAI's stage 1 only, same code).
Counts come from scripts/compare_runs.py or scripts/analysis/component_report.py
(section [8]: common, both, only QEDAI = c, only other = b).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Z = 1.959963984540054  # 97.5% normal quantile


@dataclass
class Pair:
    key: str
    family: str  # Holm family ("" = descriptive only)
    label: str
    n: int
    a: int  # both
    b: int  # only baseline
    c: int  # only QEDAI

    @property
    def d(self) -> int:
        return self.n - self.a - self.b - self.c

    @property
    def base(self) -> int:
        return self.a + self.b

    @property
    def qedai(self) -> int:
        return self.a + self.c


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_paired(pair: Pair) -> tuple[float, float, float]:
    """Difference QEDAI - baseline in solve rate, Newcombe method 10."""
    n, a, b, c, d = pair.n, pair.a, pair.b, pair.c, pair.d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:
            num = max(num - n / 2, 0.0)
        phi = num / math.sqrt(den)
    diff = p2 - p1
    lower = diff - math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    upper = diff + math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return diff, max(-1.0, lower), min(1.0, upper)


def binom_cdf(k: int, m: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    return sum(math.comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(k + 1))


def mcnemar_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), m, 0.5))


def _bisect(f, lo: float = 0.0, hi: float = 1.0) -> float:
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, m: int, alpha: float = 0.05) -> tuple[float, float]:
    lower = 0.0 if k == 0 else _bisect(lambda p: 1 - binom_cdf(k - 1, m, p) >= alpha / 2)
    upper = 1.0 if k == m else _bisect(lambda p: binom_cdf(k, m, p) <= alpha / 2)
    return lower, upper


def odds_ratio(b: int, c: int) -> tuple[float, float, float]:
    m = b + c
    if m == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = clopper_pearson(c, m)
    to_or = lambda p: math.inf if p >= 1 else p / (1 - p)
    est = math.inf if b == 0 else c / b
    return est, to_or(lo), to_or(hi)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    m = len(order)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


PAIRS = [
    # miniF2F test, model alone with 8 samples (alone arms of run 1; GLM: its single valid run)
    Pair("m-glm-8", "miniF2F", "miniF2F, GLM-4.6, alone (8) vs QEDAI", 244, 41, 2, 37),
    Pair("m-goe-8-r1", "miniF2F", "miniF2F, Goedel, alone (8) vs QEDAI run 1", 244, 148, 4, 39),
    Pair("m-kim-8-r1", "miniF2F", "miniF2F, Kimina, alone (8) vs QEDAI run 1", 244, 161, 7, 23),
    Pair("m-goe-8-r2", "miniF2F", "miniF2F, Goedel, alone (8) vs QEDAI run 2", 244, 151, 1, 42),
    Pair("m-kim-8-r2", "miniF2F", "miniF2F, Kimina, alone (8) vs QEDAI run 2", 244, 167, 1, 28),
    # compute-matched baselines: model alone with 16 samples
    Pair("m-goe-16-r1", "miniF2F", "miniF2F, Goedel, alone (16) vs QEDAI run 1", 220, 144, 6, 23),
    Pair("m-kim-16-r1", "miniF2F", "miniF2F, Kimina, alone (16) vs QEDAI run 1", 244, 172, 7, 12),
    Pair("m-goe-16-r2", "miniF2F", "miniF2F, Goedel, alone (16) vs QEDAI run 2", 220, 148, 2, 28),
    Pair("m-kim-16-r2", "miniF2F", "miniF2F, Kimina, alone (16) vs QEDAI run 2", 244, 179, 0, 16),
    # GLM-4.6 self-correction with 12 revision rounds (job 46557, finished 2026-12-26),
    # about as many samples as the sketch stage drew, vs QEDAI v1 (compare-test/qedai-glm).
    Pair("m-glm-sc12", "miniF2F", "miniF2F, GLM-4.6, self-correction (12 rounds) vs QEDAI", 244, 74, 14, 4),
    # LPBench calibration (19 problems), Kimi K3.1.  Baselines rerun with 65,536 tokens
    # per reply (job 21222, 2026-12-03); QEDAI arm from job 12964 (32,768 tokens).
    Pair("lp-kimi-alone", "LPBench", "LPBench cal., Kimi K3.1, alone (64k) vs QEDAI v2", 19, 5, 0, 4),
    Pair("lp-kimi-loop", "LPBench", "LPBench cal., Kimi K3.1, plain loop (64k) vs QEDAI v2", 19, 8, 1, 1),
    # miniF2F test, the version-2 experiment (research-v2 code, Qwen3.6-35B-A3B planner,
    # 4 Lean-feedback rounds, RTX PRO 5000 nodes; jobs 32710/32711, finished 2026-12-11).
    # Self-correction = alone with ALONE_REVISIONS=4 on the same nodes (jobs 32781/32782).
    Pair("m2-goe-sc", "miniF2F v2", "miniF2F, Goedel, self-correction (4 rounds) vs QEDAI v2", 244, 164, 18, 13),
    Pair("m2-kim-sc", "miniF2F v2", "miniF2F, Kimina, self-correction (4 rounds) vs QEDAI v2", 244, 195, 3, 6),
    Pair("m2-goe-8", "miniF2F v2", "miniF2F, Goedel, alone (8, v1 run) vs QEDAI v2", 244, 148, 4, 29),
    Pair("m2-kim-8", "miniF2F v2", "miniF2F, Kimina, alone (8, v1 run) vs QEDAI v2", 244, 166, 0, 35),
    Pair("m2-goe-r2", "miniF2F v2", "miniF2F, Goedel, QEDAI v1 run 2 vs QEDAI v2", 244, 171, 22, 6),
    Pair("m2-kim-r2", "miniF2F v2", "miniF2F, Kimina, QEDAI v1 run 2 vs QEDAI v2", 244, 193, 2, 8),
    # Prover alone with as many samples as the loop draws, no Lean feedback (40 samples,
    # jobs 47139/47140, af6f35d, finished 2026-12-28), against self-correction (4 rounds).
    # Here "baseline" = no feedback, "QEDAI" = the self-correction loop.  Goedel: 11 problems
    # returned no sample within the 2,500 s budget and count as unsolved.
    Pair("m2-goe-nofb", "miniF2F v2", "miniF2F, Goedel, alone (40, no feedback) vs self-correction", 244, 169, 10, 13),
    Pair("m2-kim-nofb", "miniF2F v2", "miniF2F, Kimina, alone (40, no feedback) vs self-correction", 244, 180, 3, 18),
    # descriptive only
    Pair("m2-goe-r1", "", "miniF2F, Goedel, QEDAI v1 run 1 vs QEDAI v2", 244, 166, 21, 11),
    Pair("m2-kim-r1", "", "miniF2F, Kimina, QEDAI v1 run 1 vs QEDAI v2", 244, 182, 2, 19),
    Pair("m2-pooled-sc", "", "miniF2F, Goedel+Kimina pooled, self-correction vs QEDAI v2", 488, 359, 21, 19),
    Pair("pn-pooled-sc", "", "ProofNet#, Goedel+Kimina pooled, self-correction vs QEDAI v1", 350, 80, 10, 6),
    Pair("pn-pooled-8", "", "ProofNet#, Goedel+Kimina pooled, alone (8) vs QEDAI v1", 350, 53, 1, 33),
    Pair("lp-kimi-alone-32k", "", "LPBench cal., Kimi alone (32k, cut off) vs QEDAI v2", 19, 3, 0, 6),
    Pair("lp-kimi-loop-32k", "", "LPBench cal., plain loop (32k, cut off) vs QEDAI v2", 19, 8, 0, 1),
    Pair("classic", "", "miniF2F 40 random, GLM alone vs classic loop", 40, 4, 3, 3),
]

# ProofNet# test, FINAL (175 problems; QEDAI v1 job 29188 completed 2026-12-12,
# self-correction with 2 rounds job 42449 completed 2026-12-13, same code and hardware).
PROOFNET = [
    Pair("pn-glm", "ProofNet#", "ProofNet#, GLM-4.6, alone (8) vs QEDAI v1", 175, 10, 0, 4),
    Pair("pn-goe", "ProofNet#", "ProofNet#, Goedel, alone (8) vs QEDAI v1", 175, 29, 0, 17),
    Pair("pn-kim", "ProofNet#", "ProofNet#, Kimina, alone (8) vs QEDAI v1", 175, 24, 1, 16),
    Pair("pn-goe-sc", "ProofNet#", "ProofNet#, Goedel, self-correction (2 rounds) vs QEDAI v1", 175, 41, 6, 5),
    Pair("pn-kim-sc", "ProofNet#", "ProofNet#, Kimina, self-correction (2 rounds) vs QEDAI v1", 175, 39, 4, 1),
    # Prover alone with 24 samples, no Lean feedback (job 46587, 7ceb81a, finished
    # 2026-12-27), against self-correction (2 rounds).  "QEDAI" = the loop here.
    Pair("pn-goe-nofb", "ProofNet#", "ProofNet#, Goedel, alone (24, no feedback) vs self-correction", 175, 32, 0, 15),
    Pair("pn-kim-nofb", "ProofNet#", "ProofNet#, Kimina, alone (24, no feedback) vs self-correction", 175, 30, 3, 13),
]


# ProofNet# hard subset, version 2 (jobs 45402 and 45404 on NODE, H200, finished
# 2026-12-22): the problems the first self-correction run (job 42449) fails, 128 for
# Goedel and 132 for Kimina.  QEDAI v2 (af6f35d, Qwen3.6 planner, 2 revision rounds,
# model repair by the prover, problem timeout 5,400 s) against a second self-correction
# run with the same 2 rounds (problem timeout 3,600 s).  Counts from ~/pn_verdict.py.
PROOFNET_V2 = [
    Pair("pn2-goe-sc", "ProofNet# v2", "ProofNet# hard, Goedel, self-corr. rerun vs QEDAI v2", 128, 0, 0, 2),
    Pair("pn2-kim-sc", "ProofNet# v2", "ProofNet# hard, Kimina, self-corr. rerun vs QEDAI v2", 132, 1, 0, 3),
    # descriptive only
    Pair("pn2-pooled-sc", "", "ProofNet# hard, pooled, self-corr. rerun vs QEDAI v2", 260, 1, 0, 5),
]

# RQ5, planner-strength study (E1, jobs 43153-43158, finished 2026-12-14): the 46 miniF2F
# problems Kimina self-correction (4 rounds) fails.  Planner arms: QEDAI v2 (af6f35d) with
# Kimina as prover and Qwen3.6 / Kimi K3.1 / Claude Opus 5.5 writing the sketches.  Controls:
# the planner model alone, 8 samples + 4 Lean-feedback rounds (Opus: 32,768 tokens per reply).
# Here "baseline" = first arm named, "QEDAI" = second arm.
E1 = [
    Pair("e1-claude-alone", "RQ5", "hard 46, Opus 5.5 alone vs QEDAI (Opus sketches)", 46, 10, 33, 0),
    Pair("e1-kimi-alone", "RQ5", "hard 46, Kimi K3.1 alone vs QEDAI (Kimi sketches)", 46, 9, 36, 0),
    Pair("e1-claude-qwen", "RQ5", "hard 46, QEDAI Qwen sketches vs QEDAI Opus sketches", 46, 4, 2, 6),
    Pair("e1-kimi-qwen", "RQ5", "hard 46, QEDAI Qwen sketches vs QEDAI Kimi sketches", 46, 3, 3, 6),
    # descriptive only
    Pair("e1-claude-kimi", "", "hard 46, QEDAI Kimi sketches vs QEDAI Opus sketches", 46, 5, 4, 5),
    Pair("e1-qwen-rerun", "", "hard 46, QEDAI Qwen sketches: v2 run (f0cebd1) vs rerun", 46, 3, 3, 3),
]


def main() -> None:
    pairs = PAIRS + PROOFNET + PROOFNET_V2 + E1
    raw = {p.key: mcnemar_exact(p.b, p.c) for p in pairs}
    adjusted: dict[str, float] = {}
    families = sorted({p.family for p in pairs if p.family})
    for family in families:
        adjusted.update(holm({p.key: raw[p.key] for p in pairs if p.family == family}))
    print("Holm families: " + ", ".join(f"{f} ({sum(p.family == f for p in pairs)} tests)" for f in families) + "\n")
    print(f"{'comparison':52s} {'n':>4s} {'base':>12s} {'QEDAI':>12s} {'b':>3s} {'c':>3s} {'diff pp [95% CI]':>24s} {'OR [95% CI]':>22s} {'p':>8s} {'p_Holm':>8s}")
    for p in pairs:
        l1, u1 = wilson(p.base, p.n)
        l2, u2 = wilson(p.qedai, p.n)
        diff, lo, hi = newcombe_paired(p)
        est, olo, ohi = odds_ratio(p.b, p.c)
        fmt = lambda x: "inf" if math.isinf(x) else ("--" if math.isnan(x) else f"{x:.1f}")
        print(
            f"{p.label:52s} {p.n:4d} {p.base:4d} ({100*p.base/p.n:4.1f}%) {p.qedai:4d} ({100*p.qedai/p.n:4.1f}%) "
            f"{p.b:3d} {p.c:3d} {100*diff:+6.1f} [{100*lo:+5.1f}, {100*hi:+5.1f}] "
            f"{fmt(est):>6s} [{fmt(olo)}, {fmt(ohi)}] {raw[p.key]:8.2g} "
            f"{(f'{adjusted[p.key]:.2g}' if p.key in adjusted else '--'):>8s}"
        )
        print(f"{'':52s}      Wilson base [{100*l1:.1f}, {100*u1:.1f}]  QEDAI [{100*l2:.1f}, {100*u2:.1f}]")

    print("\nIdentical first stage (8 samples) in three independent runs:")
    for model, counts in (("Goedel", (152, 155, 158)), ("Kimina", (168, 165, 175))):
        mean = sum(counts) / 3
        sd = math.sqrt(sum((x - mean) ** 2 for x in counts) / 2)
        print(f"  {model}: {counts}, mean {mean:.1f}, sd {sd:.1f} problems ({100*sd/244:.1f} pp)")


if __name__ == "__main__":
    main()
