"""Harmony Search optimiser (HS, with GHS / IHS / NGHS variants)."""
import logging
import os
import random
from math import exp, log
from typing import List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from hsa.objective import ObjectiveFunction
from hsa.utils import get_file_logger, make_output_dirs, weighted_sensor_count
from hsa.visualize import draw

INIT_TYPES = ("default", "centroid", "cell", "prob")

# A harmony memory entry: (positions, type_trace, fitness)
Entry = Tuple[List[List[float]], List[int], float]


class HarmonySearch:
    """Harmony Search for sensor deployment.

    A harmony is a vector of ``hmv`` sensor positions ``[x, y]``; positions
    with a negative coordinate mark unused sensors.
    """

    def __init__(
        self,
        objective_function: ObjectiveFunction,
        AoI: Sequence[float],
        cell_size: Sequence[float],
        hms: int = 30,
        hmv: int = 7,
        hmcr: float = 0.9,
        par: float = 0.3,
        BW: float = 0.2,
        lower: Sequence = (),
        upper: Sequence = (),
        radius: Sequence[float] = (5, 10),
        savedir: str = "./test/hsa",
    ):
        """
        Args:
            objective_function: fitness evaluator.
            AoI: ``[width, height]`` of the area of interest.
            cell_size: ``[cell_w, cell_h]``.
            hms: harmony memory size.
            hmv: harmony vector size.
            hmcr: harmony memory considering rate.
            par: pitch adjustment rate.
            BW: bandwidth used when adjusting a position.
            lower, upper: per-type ``[x, y]`` bounds for sensor positions.
            radius: sensing radius per sensor type.
            savedir: output directory (must not exist yet).
        """
        self.image_dir, self.log_dir = make_output_dirs(savedir)
        self._obj_function = objective_function
        self.hms = hms
        self.hmv = hmv
        self.hmcr = hmcr
        self.par = par
        self.BW = BW
        self.lower = lower
        self.upper = upper
        self.AoI = AoI
        self.cell_size = cell_size
        self.radius = radius

        self.bw_min, self.bw_max = 0.002, 0.2  # IHS
        self.par_min, self.par_max = 0.01, 0.99  # GHS / IHS
        self.mutation_prob = 0.1  # NGHS

        self.logger2 = get_file_logger(
            f"hsa.best.{os.path.abspath(savedir)}", os.path.join(self.log_dir, "best_maximum_coverage_ratio.log")
        )
        self._harmony_memory: List[Entry] = []

    # ------------------------------------------------------ initialisation
    def _random_position(self) -> List[float]:
        """Uniform random position for a randomly chosen sensor type."""
        t = random.choice([0, 1])
        x = self.lower[t][0] + (self.upper[t][0] - self.lower[t][0]) * random.random()
        y = self.lower[t][1] + (self.upper[t][1] - self.lower[t][1]) * random.random()
        return [x, y]

    def _prob_selection(self) -> List[List[float]]:
        """Rejection-sample positions weighted by their sensing probability on a 5x5 target grid."""
        targets = [[x, y] for x in np.arange(5, 46, 10) for y in np.arange(5, 46, 10)]

        def prob(s):
            p = 1
            for t in targets:
                pi = self._obj_function.psm(s, t, type=1)
                if pi >= 0.6:
                    p *= pi
            return p

        harmony = []
        for _ in range(self.hmv):
            pos = self._random_position()
            acceptance = prob(pos)
            # Accept the position with probability ``acceptance`` (note: loops
            # forever if it is 0, as in the original implementation).
            while np.random.rand() >= acceptance:
                pass
            harmony.append(pos)
        return harmony

    def _random_selection(self) -> List[List[float]]:
        return [self._random_position() for _ in range(self.hmv)]

    def _grid_cells(self):
        n_w = int(self.AoI[0] // self.cell_size[0])
        n_h = int(self.AoI[1] // self.cell_size[1])
        ids = list(range(n_h * n_w))
        random.shuffle(ids)
        return ids, n_w

    def _centroid_selection(self) -> List[List[float]]:
        """One sensor at the centre of each of ``hmv`` distinct random cells."""
        ids, n_w = self._grid_cells()
        cw, ch = self.cell_size
        return [[(i % n_w) * cw + cw / 2, (i // n_w) * ch + ch / 2] for i in ids[: self.hmv]]

    def _cell_selection(self) -> List[List[float]]:
        """One sensor at a random point of each of ``hmv`` distinct random cells."""
        ids, n_w = self._grid_cells()
        cw, ch = self.cell_size
        return [[(i % n_w) * cw + cw * random.random(), (i // n_w) * ch + ch * random.random()] for i in ids[: self.hmv]]

    def _initialize_harmony(self, init_type: str = "default") -> None:
        """Fill the harmony memory with ``hms`` evaluated harmonies."""
        if init_type not in INIT_TYPES:
            raise ValueError(f"Unknown initialization type {init_type!r}; expected one of {INIT_TYPES}")
        generate = {
            "default": self._random_selection,
            "centroid": self._centroid_selection,
            "cell": self._cell_selection,
            "prob": self._prob_selection,
        }[init_type]
        self._harmony_memory = []
        for _ in range(self._obj_function.get_hms()):
            harmony = generate()
            (fitness, _), type_trace = self._obj_function.get_fitness(harmony)
            self._harmony_memory.append((harmony, type_trace, fitness))

    # ------------------------------------------------- improvisation steps
    def _memory_consideration(self, n_iter: int, max_iter: int, mode: str = "HS") -> List[List[float]]:
        """Improvise one new harmony (pitch adjustment applied with probability ``par``)."""
        harmony = []
        if mode in ("HS", "GHS", "IHS"):
            for i in range(self.hmv):
                if random.random() < self.hmcr:
                    x, y = self._harmony_memory[random.randrange(self.hms)][0][i]
                    x, y = self._pitch_adjustment([x, y], n_iter, max_iter, mode=mode)
                else:
                    x, y = self._random_position()
                # Out-of-bounds coordinates mark the sensor as unused.
                if x > self.upper[1][0] or x < self.lower[0][0]:
                    x = -1
                if y > self.upper[1][1] or y < self.lower[0][1]:
                    y = -1
                harmony.append([x, y])
        elif mode == "NGHS":
            fits = [e[2] for e in self._harmony_memory]
            worst_ind, best_ind = int(np.argmin(fits)), int(np.argmax(fits))
            for i in range(self.hmv):
                t = random.choice([0, 1])
                x_r = [2 * b - w for b, w in zip(self._harmony_memory[best_ind][0][i], self._harmony_memory[worst_ind][0][i])]
                x_r[0] = min(x_r[0], self.upper[t][0])
                x_r[1] = min(x_r[1], self.upper[t][1])
                worst = self._harmony_memory[worst_ind][0][i]
                r = random.random()
                x_new = [worst[k] + (x_r[k] - worst[k]) * r for k in range(2)]
                if random.random() <= self.mutation_prob:
                    x_new = self._random_position()
                harmony.append(x_new)
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        return harmony

    def _pitch_adjustment(self, position: List[float], n_iter: int, max_iter: int, mode: str = "HS") -> List[float]:
        """Perturb ``position`` according to the HS variant."""
        if mode == "HS":
            if random.random() < self.par:
                rate = random.uniform(-1, 1)
                position[0] += self.BW * rate
                position[1] += self.BW * rate
        elif mode == "GHS":
            self.par = self.par_min + (self.par_max - self.par_min) * n_iter / max_iter
            if random.random() < self.par:
                best_ind = int(np.argmax([e[2] for e in self._harmony_memory]))
                position = self._harmony_memory[best_ind][0][random.randint(0, self.hmv - 1)]
        elif mode == "IHS":
            self.par = self.par_min + (self.par_max - self.par_min) * n_iter / max_iter
            self.BW = self.bw_max * exp(log(self.bw_min / self.bw_max) * n_iter / max_iter)
            if random.random() < self.par:
                rate = random.uniform(-1, 1)
                position[0] += self.BW * rate
                position[1] += self.BW * rate
        return position

    def _search(self, n_search: int, n_iter: int, max_iter: int):
        """Improvise ``n_search`` harmonies and return the best ``(harmony, fitness, trace)``."""
        best_harmony, best_trace, best = None, None, float("-inf")
        for _ in range(n_search):
            candidate = self._memory_consideration(n_iter, max_iter)
            (fitness, _), trace = self._obj_function.get_fitness(candidate)
            if fitness > best:
                best, best_harmony, best_trace = fitness, candidate, trace
        return best_harmony, best, best_trace

    def _new_harmony_consideration(self, harmony, fitness: float, type_trace) -> int:
        """Replace the worst memory entry if the new harmony is not worse; return the best index."""
        fits = [e[2] for e in self._harmony_memory]
        worst_ind = fits.index(min(fits))
        best_ind = fits.index(max(fits))
        if fitness >= fits[worst_ind]:
            self._harmony_memory[worst_ind] = (harmony, type_trace, fitness)
        if fitness > fits[best_ind]:
            best_ind = worst_ind
        return best_ind

    # ------------------------------------------------------------- running
    def run(
        self,
        init_type: str = "default",
        steps: int = 100,
        order: int = 0,
        logger: Optional[logging.Logger] = None,
    ):
        """Run one optimisation and return ``(fitness, coverage, n_used, weighted_n_used)``."""
        logger = logger or self.logger2
        self._initialize_harmony(init_type)

        best_ind = -1
        for i in tqdm(range(steps)):
            new_harmony, new_fitness, new_trace = self._search(1, i, steps)
            new_best_ind = self._new_harmony_consideration(new_harmony, new_fitness, new_trace)
            if new_best_ind != best_ind:
                best_ind = new_best_ind
                best_harmony, best_type, best_fitness = self._harmony_memory[best_ind]
                logger.info(
                    f"Step: {i}\n Best harmony: {best_harmony}\n Type: {best_type}\n Best_fitness: {best_fitness}"
                )
                logger.info("-" * 84)

        best_harmony, best_type, best_fitness = self._harmony_memory[best_ind]
        used_nodes = [n for n in best_harmony if n[0] > 0 and n[1] > 0]
        coverage, covered = self._obj_function.coverage_ratio(used_nodes, best_type)
        n_used = len(used_nodes)
        n_weighted = weighted_sensor_count(best_type)

        draw(
            used_nodes, best_type, covered, os.path.join(self.image_dir, f"fig{order}.png"),
            H=self.AoI[1], W=self.AoI[0], R=self.radius, cell_H=self.cell_size[1], cell_W=self.cell_size[0],
        )
        self.logger2.info(
            f"Best harmony: {best_harmony}\nType: {best_type}\nBest_fitness: {best_fitness}\n"
            f"Corresponding coverage: {coverage} \nCorresponding sensors: {n_used} and {n_weighted}"
        )
        self.logger2.info("-" * 84)
        return best_fitness, coverage, n_used, n_weighted

    def test(self, init_type: str = "default", steps: int = 60000, num_run: int = 12) -> None:
        """Repeat :meth:`run` ``num_run`` times and log mean/std of every metric."""
        coverage, fitness, used, corr, cost = [], [], [], [], []
        for i in range(num_run):
            logger = get_file_logger(
                f"hsa.run.{os.path.abspath(self.log_dir)}.{i}", os.path.join(self.log_dir, f"output{i}.log")
            )
            f, cov, n_used, n_weighted = self.run(init_type, steps, i, logger)
            coverage.append(cov)
            fitness.append(f)
            used.append(n_used)
            corr.append(n_weighted / self.hmv)
            cost.append(cov - n_weighted / self.hmv)

        self.logger2.info("-" * 84)
        for name, vals in [("Coverage", coverage), ("Used", used), ("Corr Used", corr), ("Cost", cost), ("Fitness", fitness)]:
            self.logger2.info(f"{name} mean, std : {np.mean(vals)} and {np.std(vals)}")
