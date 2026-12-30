"""冻结的合成数据生成模型与两项共同判定。"""

from itertools import combinations

import numpy as np

WEEKS = 32
SLOTS_PER_WEEK = 8
ENTRIES_PER_WEEK = 2
MC_DRAWS = 999
BOOTSTRAP_DRAWS = 1999
ALPHA = 0.05
CI_LEVEL = 0.95
CI_LOWER_THRESHOLD = 0.0

DEMO_DATA_SEED = 202601
DEMO_MC_SEED = 202602
DEMO_BOOTSTRAP_SEED = 202603
DEMO_SHIFT = 0.70


def generate_sample(rng: np.random.Generator, shift: float):
    """生成独立周、周内共享扰动以及每周等量的随机抽取位置。

    零效应下，抽取位置与分数独立且均匀可交换。
    非零效应下，给抽取位置注入均值为 shift 的周级合成扰动，
    其周际标准差为 abs(shift) 的 0.35 倍。
    """
    scores = rng.normal(size=(WEEKS, 1)) + rng.normal(
        size=(WEEKS, SLOTS_PER_WEEK)
    )
    entries = np.sort(
        np.argsort(rng.random(scores.shape), axis=1)[:, :ENTRIES_PER_WEEK],
        axis=1,
    )
    weekly_shift = rng.normal(loc=shift, scale=abs(shift) * 0.35, size=WEEKS)
    scores[np.arange(WEEKS)[:, None], entries] += weekly_shift[:, None]
    return scores, entries


def demo_samples():
    """两个固定情景使用相同的合成底噪和抽取位置。"""
    for label, shift in (("零效应", 0.0), ("注入合成效应", DEMO_SHIFT)):
        scores, entries = generate_sample(np.random.default_rng(DEMO_DATA_SEED), shift)
        yield label, scores, entries


def weekly_contrasts(scores: np.ndarray, entries: np.ndarray) -> np.ndarray:
    selected = scores[np.arange(len(scores))[:, None], entries]
    return selected.mean(axis=1) - scores.mean(axis=1)


def random_entry_pvalue(
    scores: np.ndarray, entries: np.ndarray, rng: np.random.Generator
) -> float:
    """逐周均匀有放回抽取组合；每个组合内部的位置互不重复。"""
    observed = weekly_contrasts(scores, entries).mean()
    # 示例的机会集合很小，先枚举单周合法组合，再独立抽取各周的组合。
    patterns = np.array(list(combinations(range(scores.shape[1]), entries.shape[1])))
    possible = scores[:, patterns].mean(axis=2) - scores.mean(axis=1, keepdims=True)
    draws = rng.integers(len(patterns), size=(MC_DRAWS, len(scores)))
    null_statistics = possible[np.arange(len(scores))[None, :], draws].mean(axis=1)
    # 单侧检验，包含相同统计量，使用加一修正。
    return float((1 + np.count_nonzero(null_statistics >= observed)) / (MC_DRAWS + 1))


def weekly_bootstrap_ci(
    scores: np.ndarray, entries: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    """等权周统计量已含整周数据，重采样这些统计量等价于重采样整周。"""
    contrasts = weekly_contrasts(scores, entries)
    weeks = rng.integers(len(contrasts), size=(BOOTSTRAP_DRAWS, len(contrasts)))
    statistics = contrasts[weeks].mean(axis=1)
    tail = (1 - CI_LEVEL) / 2
    lower, upper = np.quantile(statistics, [tail, 1 - tail])
    return float(lower), float(upper)


def mc_passes(p_value: float) -> bool:
    return p_value <= ALPHA


def ci_passes(interval: tuple[float, float]) -> bool:
    return interval[0] > CI_LOWER_THRESHOLD


def verdict(passed: bool) -> str:
    return "通过" if passed else "否决"
