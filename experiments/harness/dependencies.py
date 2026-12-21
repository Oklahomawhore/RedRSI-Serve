"""Inspect FreeHand's local packages without changing the notebook's import path."""

import shlex
from importlib.metadata import distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def missing_packages(target: Path) -> str:
    """Return shell-quoted pip arguments for absent, active requirements only.

    Preserve preinstalled versions, including versions outside the requested
    range. The real CLI smoke check determines compatibility with the host.
    """
    local = list(distributions(path=[str(target)]))
    if not any(canonicalize_name(d.name) == "freehand-ai" for d in local):
        raise RuntimeError(f"Missing FreeHand distribution metadata in {target}")

    available = {canonicalize_name(d.name) for d in distributions() if d.name}
    available.update(canonicalize_name(d.name) for d in local)
    missing = set()
    for dist in local:
        for spec in dist.requires or ():
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            if canonicalize_name(req.name) not in available:
                missing.add(req.name + str(req.specifier))
    return shlex.join(sorted(missing))
