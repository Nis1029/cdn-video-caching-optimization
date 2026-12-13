"""Run every experiment (or only redraw the figures with --plot). Usage: python -m experiments.run_all [--plot] [--quick]"""

import sys

from experiments import (e0_formulation, e1_scalability, e2_quality, e3_sensitivity, e4_zipf, e5_robustness, e6_baselines,
                         e7_improvements, example_map, graphical_abstract)
from experiments.common import RESULTS, environment

if __name__ == "__main__":
    plot_only, quick = "--plot" in sys.argv, "--quick" in sys.argv
    if not plot_only:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "environment.txt").write_text(environment() + "\n")
    for mod in (e0_formulation, e1_scalability, e2_quality, e3_sensitivity, e4_zipf, e5_robustness, e6_baselines,
                e7_improvements):   # E7 reads E1/E2 results, so it runs after them
        print(f"=== {mod.__name__}", flush=True)
        mod.plot(None) if plot_only else mod.plot(mod.run(quick))
    example_map.main(n_videos=50 if quick else 500)
    if quick:   # the abstract quotes the full-size E2 settings, which --quick does not produce
        print("skipping graphical_abstract in --quick mode")
    else:
        graphical_abstract.main()
