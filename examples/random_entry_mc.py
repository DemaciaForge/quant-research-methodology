"""随机入场蒙特卡洛零模型（纯合成机会集合）。"""

import numpy as np

from common import (
    ALPHA,
    DEMO_MC_SEED,
    ENTRIES_PER_WEEK,
    MC_DRAWS,
    SLOTS_PER_WEEK,
    WEEKS,
    demo_samples,
    mc_passes,
    random_entry_pvalue,
    verdict,
)


def main() -> None:
    print("随机入场蒙特卡洛零模型")
    print(f"{WEEKS} 周 / 每周 {SLOTS_PER_WEEK} 个可选位置 / 抽取 {ENTRIES_PER_WEEK} 个")
    print(f"模拟次数 {MC_DRAWS}，单侧门槛 p ≤ {ALPHA}")
    for label, scores, entries in demo_samples():
        p_value = random_entry_pvalue(scores, entries, np.random.default_rng(DEMO_MC_SEED))
        print(f"{label}：p = {p_value:.4f}；判定：{verdict(mc_passes(p_value))}")


if __name__ == "__main__":
    main()
