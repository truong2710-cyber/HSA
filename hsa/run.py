"""Command-line entry point: run repeated HSA / Bee Algorithm experiments.

Example::

    python -m hsa.run --W 1000 --H 1000 --radius 50 100 --hmv 100 --hms 50 \\
        --cellw 100 --cellh 100 --numrun 10 --iter 60000 \\
        --savedir ./results/bacgiang --data bacgiang --typeinit default
"""
import argparse
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # figures are only written to disk

from hsa.bee_algorithm import BeeAlgorithm  # noqa: E402
from hsa.harmony_search import HarmonySearch  # noqa: E402
from hsa.objective import ObjectiveFunction  # noqa: E402
from hsa.utils import make_targets  # noqa: E402


def run_experiment(args: argparse.Namespace) -> None:
    """Build the problem from parsed ``args`` and run the selected algorithm."""
    w, h, radius = args.W, args.H, args.radius
    targets = make_targets(w, h, args.cellw, args.cellh)
    obj_func = ObjectiveFunction(
        args.hmv, args.hms, targets, types=2, radius=radius, w=w, h=h,
        cell_h=args.cellh, cell_w=args.cellw, data=args.data,
    )
    print(f"min/max sensors: {obj_func.min_noS}/{obj_func.max_noS}; HMV: {args.hmv}")

    if args.algo == "hsa":
        hsa = HarmonySearch(
            AoI=[w, h], cell_size=[args.cellw, args.cellh], objective_function=obj_func,
            hms=args.hms, hmv=args.hmv, hmcr=args.hcmr, par=args.par, BW=args.bw,
            lower=[[r / 2, r / 2] for r in radius],
            upper=[[w - radius[0] / 2, h - radius[0] / 2], [w - radius[1] / 2, h - radius[1] / 2]],
            radius=radius, savedir=args.savedir,
        )
        hsa.test(args.typeinit, args.iter, num_run=args.numrun)
    else:
        ba = BeeAlgorithm(
            AoI=[w, h], cell_size=[args.cellw, args.cellh], objective_function=obj_func,
            num_iter=args.iter, sol_len=args.hmv, save_dir=args.savedir,
        )
        ba.test(num_test=args.numrun)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sensor deployment with Harmony Search / Bee Algorithm")
    p.add_argument("--W", type=int, default=50, help="area width")
    p.add_argument("--H", type=int, default=50, help="area height")
    p.add_argument("--radius", nargs=2, type=int, required=True, metavar=("R0", "R1"),
                   help="sensing radius of the two sensor types")
    p.add_argument("--hms", type=int, default=50, help="harmony memory size")
    p.add_argument("--hmv", type=int, default=25, help="harmony vector size (max sensors)")
    p.add_argument("--cellw", type=int, default=10, help="cell width")
    p.add_argument("--cellh", type=int, default=10, help="cell height")
    p.add_argument("--hcmr", type=float, default=0.9, help="harmony memory considering rate")
    p.add_argument("--par", type=float, default=0.3, help="pitch adjustment rate")
    p.add_argument("--bw", type=float, default=0.2, help="pitch adjustment bandwidth")
    p.add_argument("--iter", type=int, default=60000, help="iterations per run")
    p.add_argument("--numrun", type=int, default=12, help="independent runs")
    p.add_argument("--typeinit", default="prob", choices=["default", "centroid", "cell", "prob"],
                   help="harmony memory initialisation")
    p.add_argument("--savedir", default="savedir", help="output directory (must not exist)")
    p.add_argument("--data", default="hanoi", help="terrain dataset in data/, or aoi1/aoi2 for flat 2D")
    p.add_argument("--algo", default="hsa", choices=["hsa", "bee"])
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
