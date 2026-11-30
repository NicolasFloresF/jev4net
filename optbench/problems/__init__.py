"""Problem registry: task name -> class."""

from .channel import ChannelAssignment
from .controller import ControllerPlacement
from .design import DesignFeasibility, DesignSelection
from .leo import LEOAssociation
from .offload import EdgeOffloading
from .portfolio import AslibSelection, Hardness, SolverSelection
from .sfc import SFCPlacement
from .sleep import LinkSleeping
from .te import TEPaths
from .vm import VMPlacement

REGISTRY = {c.name: c for c in (
    TEPaths, LinkSleeping, VMPlacement, SFCPlacement, ControllerPlacement, ChannelAssignment,
    EdgeOffloading, LEOAssociation, DesignSelection, DesignFeasibility, SolverSelection, Hardness,
    AslibSelection,
)}


def get(name: str, **args):
    if name not in REGISTRY:
        raise KeyError(f"unknown task {name!r}; known: {', '.join(REGISTRY)}")
    return REGISTRY[name](**args)
