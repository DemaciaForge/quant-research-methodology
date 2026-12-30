"""周聚类自举置信区间（纯合成分数差）。"""

import numpy as np

from common import (
    BOOTSTRAP_DRAWS,
    CI_LEVEL,
    CI_LOWER_THRESHOLD,
    DEMO_BOOTSTRAP_SEED,
    ci_passes,
    demo_samples,
    verdict,
    weekly_bootstrap_ci,
    weekly_contrasts,
)


def main() -> None:
    print("周聚类自举置信区间")
    print(
        f"整周重采样 {BOOTSTRAP_DRAWS} 次，{CI_LEVEL:.0%} 百分位 CI，"
        f"通过条件为下界 > {CI_LOWER_THRESHOLD:g}"
    )
    for label, scores, entries in demo_samples():
        estimate = weekly_contrasts(scores, entries).mean()
        interval = weekly_bootstrap_ci(
            scores, entries, np.random.default_rng(DEMO_BOOTSTRAP_SEED)
        )
        print(
            f"{label}：合成分数差 = {estimate:.4f}，"
            f"CI [{interval[0]:.4f}, {interval[1]:.4f}]；"
            f"判定：{verdict(ci_passes(interval))}"
        )


if __name__ == "__main__":
    main()
