"""在独立合成前向样本上模拟完整联合通过率。"""

from math import sqrt
from statistics import NormalDist

import numpy as np

from common import (
    CI_LEVEL,
    WEEKS,
    ci_passes,
    generate_sample,
    mc_passes,
    random_entry_pvalue,
    verdict,
    weekly_bootstrap_ci,
)

POWER_SEED = 202604
REPETITIONS = 600
MIN_SHIFT = 0.50
MIN_POWER = 0.80
MAX_FALSE_PASS = 0.05


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """独立重复模拟的二项比例 Wilson 区间。"""
    proportion = successes / trials
    z = NormalDist().inv_cdf((1 + CI_LEVEL) / 2)
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    half_width = (
        z * sqrt(proportion * (1 - proportion) / trials + z**2 / (4 * trials**2))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def simulate(shift: float, rng: np.random.Generator) -> tuple[int, int, int]:
    mc_count = ci_count = joint_count = 0
    for _ in range(REPETITIONS):
        scores, entries = generate_sample(rng, shift)
        mc_ok = mc_passes(random_entry_pvalue(scores, entries, rng))
        ci_ok = ci_passes(weekly_bootstrap_ci(scores, entries, rng))
        mc_count += int(mc_ok)
        ci_count += int(ci_ok)
        joint_count += int(mc_ok and ci_ok)
    return mc_count, ci_count, joint_count


def report(label: str, counts: tuple[int, int, int]) -> tuple[float, float]:
    mc_count, ci_count, joint_count = counts
    interval = wilson_interval(joint_count, REPETITIONS)
    print(
        f"{label}：MC {mc_count}/{REPETITIONS}，CI {ci_count}/{REPETITIONS}，"
        f"联合 {joint_count}/{REPETITIONS} = {joint_count / REPETITIONS:.1%}，"
        f"Wilson CI [{interval[0]:.1%}, {interval[1]:.1%}]"
    )
    return interval


def main() -> None:
    print("功效模拟（随机化检验与自举 CI 联合通过）")
    print(f"每次生成 {WEEKS} 周新样本，每个情景独立重复 {REPETITIONS} 次")
    null_seed, alternative_seed = np.random.SeedSequence(POWER_SEED).spawn(2)
    null_interval = report("零效应", simulate(0.0, np.random.default_rng(null_seed)))
    power_interval = report(
        f"最小合成效应（抽取位置分数偏移 {MIN_SHIFT:g}）",
        simulate(MIN_SHIFT, np.random.default_rng(alternative_seed)),
    )
    null_ok = null_interval[1] <= MAX_FALSE_PASS
    power_ok = power_interval[0] >= MIN_POWER
    print(f"零效应误通过率 CI 上界 ≤ {MAX_FALSE_PASS:.0%}：{verdict(null_ok)}")
    print(f"最小效应联合通过率 CI 下界 ≥ {MIN_POWER:.0%}：{verdict(power_ok)}")
    print(f"功效关联合判定：{verdict(null_ok and power_ok)}")


if __name__ == "__main__":
    main()
