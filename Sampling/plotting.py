from __future__ import annotations
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .experiment import Experiment

# Every plot artifact an Experiment can write into its output_dir; a directory is
# only ever pruned if it contains one of these.
PLOT_ARTIFACTS = frozenset({
    "mmd_over_time.png",
    "flow_landscape_2d.png", "flow_landscape_2d.gif",
    "coord_morph.png", "coord_morph.gif",
})

# Every Experiment constructed this session registers here (see Experiment.__post_init__).
_REGISTRY: list["Experiment"] = []


def prune_orphan_plots(experiments: list["Experiment"] | None = None) -> None:
    """Delete plot artifacts left behind by experiments no longer defined in the run.

    "Active" directories are the output_dirs of ``experiments`` (defaults to every
    Experiment constructed this session). Starting from the directory that contains
    the entry-point script, any directory holding a PLOT_ARTIFACTS file that is not
    an active output_dir has its known plot files removed; emptied subdirectories
    are removed too. The script's own directory is never removed.
    """
    experiments = experiments if experiments is not None else _REGISTRY
    if not experiments:
        return

    script = sys.argv[0] if sys.argv else ""
    if not script:
        return
    root = os.path.realpath(os.path.dirname(os.path.abspath(script)))
    if not os.path.isdir(root):
        return

    active = {os.path.realpath(e.output_dir) for e in experiments}

    for dirpath, _dirnames, filenames in os.walk(root):
        rp = os.path.realpath(dirpath)
        if rp in active:
            continue
        hits = [f for f in filenames if f in PLOT_ARTIFACTS]
        if not hits:
            continue
        # run.json rides along with an orphaned dir's plots but never triggers pruning
        if "run.json" in filenames:
            hits.append("run.json")

        for name in hits:
            os.remove(os.path.join(dirpath, name))
            print(f"[prune] removed orphan plot {os.path.join(dirpath, name)}")

        if rp != root:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
                print(f"[prune] removed empty orphan directory {dirpath}")
            else:
                print(f"[prune] kept {dirpath}: non-plot files remain")
