"""Per-interval energy consumption of a deployment (first-order radio model).

Usage::

    python -m hsa.energy --path new/test/log/best_maximum_coverage_ratio.log \\
        --W 1000 --H 1000 --cellw 100 --cellh 100 --radius 50 100 --data bacgiang --is_3d
"""
import argparse
import math
from typing import Callable, List, Optional, Sequence

from hsa.dataset import import_data
from hsa.logparse import extract
from hsa.utils import make_targets

INTERVAL = 0.75  # s
P_S_BASE = 0.005  # W, sensing power of the cheap sensor type
P_S = [P_S_BASE, 4 * P_S_BASE]  # sensing power per sensor type
PACKAGE_SIZE = 4000  # bits

E_FS = 1e-11  # free-space amplifier energy (J/bit/m^2)
E_MP = 13e-16  # multi-path amplifier energy (J/bit/m^4)
E_ELEC = 5e-8  # electronics energy (J/bit)
D0 = math.sqrt(E_FS / E_MP)  # crossover distance


def distance(a: Sequence[float], b: Sequence[float], is_3d: bool = False) -> float:
    """Euclidean distance between ``a`` and ``b`` (3D when ``is_3d``)."""
    dims = 3 if is_3d else 2
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))


def calculate_energy(
    harmony: Sequence[Sequence[float]],
    type_trace: Sequence[int],
    targets: Sequence[Sequence[float]],
    base: Sequence[float],
    radius: Sequence[float],
    z: Optional[Callable[[float, float], float]] = None,
) -> float:
    """Energy (J) spent by all sensors of ``harmony`` in one reporting interval.

    Every sensor reports one packet per target it covers to the base station.
    Pass the terrain lookup ``z`` to use 3D distances.
    """
    is_3d = z is not None
    if is_3d:
        base = [base[0], base[1], z(base[0], base[1])]
        targets = [[t[0], t[1], z(t[0], t[1])] for t in targets]

    comm_energy = 0.0
    sensing_energy = 0.0
    for sensor, t in zip(harmony, type_trace):
        if is_3d:
            sensor = [sensor[0], sensor[1], z(sensor[0], sensor[1])]
        reach = radius[t] + radius[t] / 2  # sensing radius + uncertainty range
        num_packages = sum(1 for target in targets if distance(sensor, target, is_3d) <= reach)

        d = distance(sensor, base, is_3d)
        trans = PACKAGE_SIZE * (E_ELEC + E_FS * d**2) if d < D0 else PACKAGE_SIZE * (E_ELEC + E_MP * d**4)
        recv = PACKAGE_SIZE * E_ELEC
        comm_energy += (trans + recv) * num_packages
        sensing_energy += P_S[t] * INTERVAL
    return comm_energy + sensing_energy


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute energy consumption of logged deployments.")
    p.add_argument("--path", required=True, help="path to best_maximum_coverage_ratio.log")
    p.add_argument("--is_3d", action="store_true", help="use 3D distances (needs a terrain dataset)")
    p.add_argument("--data", default="aoi1", help="dataset name; 'aoi1'/'aoi2' are flat areas")
    p.add_argument("--W", type=int, default=100, help="area width")
    p.add_argument("--H", type=int, default=100, help="area height")
    p.add_argument("--cellw", type=int, default=10)
    p.add_argument("--cellh", type=int, default=10)
    p.add_argument("--radius", nargs="+", type=int, default=[5, 10], help="sensing radius of each type")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    z = None
    if args.is_3d:
        if args.data in ("aoi1", "aoi2"):
            raise SystemExit("--is_3d requires a terrain dataset (e.g. --data hanoi)")
        z = import_data(args.data)[0]

    targets = make_targets(args.W, args.H, args.cellw, args.cellh)
    base = [0.4 * args.W, 0.4 * args.H]

    harmonies, type_traces = extract(args.path)
    energies = []
    for harmony, type_trace in zip(harmonies, type_traces):
        used = [s for s in harmony if s[0] > 0 and s[1] > 0]
        if len(used) != len(type_trace):
            raise ValueError("harmony and type trace have different lengths")
        energy = calculate_energy(used, type_trace, targets, base, args.radius, z)
        print(f"Total energy in one interval: {energy} J")
        energies.append(energy)

    if not energies:
        raise SystemExit(f"No harmonies found in {args.path}")
    print(f"Average energy consumption in an interval: {sum(energies) / len(energies)} J")


if __name__ == "__main__":
    main()
