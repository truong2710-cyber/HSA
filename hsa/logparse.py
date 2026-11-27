"""Parse the ``best_maximum_coverage_ratio.log`` files written by the optimisers."""
import ast
import re
from typing import List, Tuple

_HARMONY_RE = re.compile(r"Best harmony: (\[\[.*?\]\])")
_TYPE_RE = re.compile(r"Type: (.+)")


def extract(file_path: str) -> Tuple[List[list], List[list]]:
    """Return ``(best_harmonies, type_traces)`` found in a result log.

    Each harmony is a list of ``[x, y]`` positions and each type trace the
    matching list of sensor types (0 or 1).
    """
    with open(file_path, "r") as f:
        content = f.read()
    harmonies = [ast.literal_eval(h) for h in _HARMONY_RE.findall(content)]
    types = [ast.literal_eval(t) for t in _TYPE_RE.findall(content)]
    return harmonies, types
