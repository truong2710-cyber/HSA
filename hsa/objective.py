"""Coverage / spacing objective shared by all optimisers."""
import math
import random
from typing import List, Optional, Sequence, Tuple

from hsa.dataset import import_data

FLAT_DATASETS = ("aoi1", "aoi2")  # datasets without terrain: 2D distances


class ObjectiveFunction:
    """Fitness of a sensor deployment.

    Sensors come in several types, each with sensing radius ``R`` and
    uncertainty range ``R / 2`` (probabilistic sensing model). A target is
    covered when its joint detection probability reaches ``threshold``.
    """

    def __init__(
        self,
        hmv: int,
        hms: int,
        targets: Sequence[Sequence[float]],
        types: int = 2,
        radius: Sequence[float] = (0, 0),
        alpha1: float = 1,
        alpha2: float = 0,
        beta1: float = 1,
        beta2: float = 0.5,
        threshold: float = 0.9,
        w: int = 100,
        h: int = 100,
        cell_h: float = 10,
        cell_w: float = 10,
        data: str = "hanoi",
    ):
        """
        Args:
            hmv: harmony vector size (maximum number of sensors).
            hms: harmony memory size.
            targets: target point coordinates.
            types: number of sensor types.
            radius: sensing radius of each type.
            alpha1, alpha2, beta1, beta2: parameters of the probabilistic sensing model.
            threshold: minimum joint detection probability for a target to count as covered.
            w, h: width and height of the area of interest.
            cell_w, cell_h: cell size.
            data: terrain dataset name; ``aoi1``/``aoi2`` use flat 2D geometry.
        """
        self.hmv = hmv
        self.hms = hms
        self.targets = targets
        self.radius = list(radius)
        self.ue = [r / 2 for r in self.radius]
        self.alpha1, self.alpha2 = alpha1, alpha2
        self.beta1, self.beta2 = beta1, beta2
        self.threshold = threshold
        self.type_sensor = range(types)
        self.w, self.h = w, h
        self.cell_h, self.cell_w = cell_h, cell_w

        self.no_cell = (w // cell_w) * (h // cell_h)
        self.min_noS = w * h // ((max(self.radius) ** 2) * 9)
        self.max_noS = w * h // (min(self.radius) ** 2)
        self.z = import_data(data)[0] if data not in FLAT_DATASETS else None

        if self.z is None:
            self.max_diagonal = max(
                self._distance([w, h], [r + u, r + u]) for r, u in zip(self.radius, self.ue)
            )
        else:
            self.max_diagonal = max(
                self._distance3d(
                    [w, h, self.z(w, h)], [r + u, r + u, self.z(r + u, r + u)]
                )
                for r, u in zip(self.radius, self.ue)
            )

    # ------------------------------------------------------------------ API
    def get_hms(self) -> int:
        return self.hms

    def get_radius(self) -> List[float]:
        return self.radius

    def get_fitness(self, harmony: Sequence[Sequence[float]]) -> Tuple[Tuple[float, float], Optional[List[int]]]:
        """Evaluate a harmony.

        Sensors with a negative coordinate are unused slots. Types are drawn
        at random for the used sensors.

        Returns:
            ``((fitness, coverage_ratio), type_trace)``.
        """
        used = [s for s in harmony if s[0] >= 0 and s[1] >= 0]
        if len(used) < self.min_noS:
            return (float("-inf"), 0), []

        type_trace = [random.choice([0, 1]) for _ in used]
        coverage_ratio, _ = self.coverage_ratio(used, type_trace)
        fitness = (coverage_ratio * self._md(used) * self.max_diagonal * 0.5) / len(used)
        return (fitness, coverage_ratio), type_trace

    def coverage_ratio(self, node_list, type_assignment) -> Tuple[float, list]:
        """Return the coverage ratio and the list of covered targets."""
        covered = []
        for target in self.targets:
            miss = 1.0
            for sensor, t in zip(node_list, type_assignment):
                p = self.psm(sensor, target, t)
                if p == 0:
                    continue
                miss *= 1 - p
            if 1 - miss >= self.threshold:
                covered.append(target)
        return len(covered) / self.no_cell, covered

    def original_fitness(self, node_list, type_assignment) -> float:
        """Fitness used by the Bee Algorithm baseline: coverage x sensing cost x spacing."""
        return self.coverage_ratio(node_list, type_assignment)[0] * self._senscost(node_list) * self._md(node_list)

    def psm(self, x, y, type: int) -> float:
        """Probabilistic sensing model: detection probability of ``y`` by a sensor at ``x``."""
        if self.z is None:
            d = self._distance(x, y)
        else:
            d = self._distance3d([x[0], x[1], self.z(x[0], x[1])], [y[0], y[1], self.z(y[0], y[1])])

        r, ue = self.radius[type], self.ue[type]
        if d < r - ue:
            return 1
        if d > r + ue:
            return 0
        lambda1 = math.pow(ue - r + d, self.beta1)
        lambda2 = math.pow(ue + r - d, self.beta2)
        return math.exp(-(self.alpha1 * lambda1 / lambda2 + self.alpha2))

    # ------------------------------------------------------------ internals
    def _senscost(self, node_list) -> float:
        x = (len(node_list) - self.min_noS) / (self.max_noS - self.min_noS)
        return 1 / (x + 0.1)

    def _md(self, node_list) -> float:
        """Minimum pairwise sensor distance, normalised by ``max_diagonal``."""
        best = float("inf")
        for a in node_list:
            for b in node_list:
                if a == b:
                    continue
                if self.z is None:
                    d = self._distance(a, b)
                else:
                    d = self._distance3d([a[0], a[1], self.z(a[0], a[1])], [b[0], b[1], self.z(b[0], b[1])])
                best = min(best, d)
        if best == float("inf"):
            best = 0.0
        return best / self.max_diagonal

    @staticmethod
    def _distance(x1, x2) -> float:
        return math.sqrt((x1[0] - x2[0]) ** 2 + (x1[1] - x2[1]) ** 2)

    @staticmethod
    def _distance3d(x1, x2) -> float:
        return math.sqrt((x1[0] - x2[0]) ** 2 + (x1[1] - x2[1]) ** 2 + (x1[2] - x2[2]) ** 2)
