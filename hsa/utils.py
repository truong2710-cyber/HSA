"""Small helpers shared by the optimisers."""
import logging
import os
from typing import List, Sequence, Tuple


def make_targets(width: float, height: float, cell_w: float, cell_h: float) -> List[List[float]]:
    """Return the centre of every grid cell covering the area of interest.

    Targets are ordered column by column (x outer loop, y inner loop).
    """
    targets = []
    x = cell_w / 2
    while x < width:
        y = cell_h / 2
        while y < height:
            targets.append([x, y])
            y += cell_h
        x += cell_w
    return targets


def make_output_dirs(root_dir: str) -> Tuple[str, str]:
    """Create ``<root>/plot`` and ``<root>/log`` and return ``(image_dir, log_dir)``.

    Raises:
        FileExistsError: if ``root_dir`` already exists, so earlier results
            are never overwritten.
    """
    if os.path.exists(root_dir):
        raise FileExistsError(f"Output directory already exists: {root_dir!r}. Choose another --savedir.")
    image_dir = os.path.join(root_dir, "plot")
    log_dir = os.path.join(root_dir, "log")
    os.makedirs(image_dir)
    os.makedirs(log_dir)
    return image_dir, log_dir


def get_file_logger(name: str, path: str) -> logging.Logger:
    """Return an INFO-level logger writing ``LEVEL: message`` lines to ``path``."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    return logger


def weighted_sensor_count(type_trace: Sequence[int]) -> float:
    """Cost-equivalent number of sensors: type-1 counts as 1, type-0 as 0.5."""
    ones = sum(type_trace)
    return ones + (len(type_trace) - ones) / 2
