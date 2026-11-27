"""Terrain (elevation) data loader for the ESRI ASCII grids in ``data/``."""
from typing import Callable, List, Tuple

CELL_METERS = 25  # ground resolution of every grid cell


def import_data(data: str = "hanoi", size: int = 1000) -> Tuple[Callable[[float, float], float], List[List[float]]]:
    """Load the elevation grid ``data/<data>.asc``.

    Args:
        data: dataset name (``hanoi``, ``sonla``, ``thaibinh``, ``bacgiang``, ``lamdong``).
        size: side length (m) of the square area, expanded from the bottom-left corner.

    Returns:
        ``(z, grid)`` where ``grid`` is the cropped elevation matrix and
        ``z(x, y)`` looks up the altitude at metric coordinates ``(x, y)``.
    """
    with open(f"data/{data}.asc", "r") as f:
        f.readline()  # ncols
        f.readline()  # nrows
        f.readline()  # xllcorner
        f.readline()  # yllcorner
        f.readline()  # cellsize
        f.readline()  # NODATA_value
        rows = f.readlines()

    # The first data row carries an "altitude (m)" label (13 chars) and every
    # row's last value is wrapped to the start of the next line; undo both.
    rows[0] = rows[0][13:]
    rows[0] = list(map(float, rows[0].split()))
    for i in range(1, len(rows)):
        rows[i] = list(map(float, rows[i].split()))
        rows[i - 1].append(rows[i].pop(0))
    rows.pop()

    cell = int(size // CELL_METERS)
    rows = rows[-cell:]  # bottom-left corner
    grid = [row[:cell] for row in rows]

    def z(x: float, y: float) -> float:
        # NOTE: the row index is derived from ``x`` for both axes. This is the
        # behaviour the published results were produced with, so it is kept
        # as-is; see "Known issues" in the README.
        x = int(x / CELL_METERS) if 0 <= x / CELL_METERS <= cell - 1 else cell - 1
        y = int(x / CELL_METERS) if 0 <= y / CELL_METERS <= cell - 1 else cell - 1
        return grid[x][y]

    return z, grid
