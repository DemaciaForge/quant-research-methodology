"""一键运行全部合成示例。"""

import power_simulation
import random_entry_mc
import weekly_cluster_bootstrap


def main() -> None:
    for example in (random_entry_mc, weekly_cluster_bootstrap, power_simulation):
        example.main()
        print()


if __name__ == "__main__":
    main()
