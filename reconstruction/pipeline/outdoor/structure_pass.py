"""Compatibility entry point for the optional broad-roof stage."""

import sys

from coreio import exclusive, path_for
from scene_pipeline.buildings.assembly import run
from scene_pipeline.buildings.handoff import input_links
from scene_pipeline.buildings.inventory import combine, objects_away_from_roofs
from scene_pipeline.buildings.surface import revise_surface


def __getattr__(name):
    # The former explicit builder imports remain available to legacy callers.
    if name in {"geometry", "scope", "floor_test", "materials", "seat"}:
        import builders

        return getattr(builders, name)
    raise AttributeError(name)


def main():
    site, parent, batch = sys.argv[1:4]
    root, dest = path_for(site, parent), path_for(site, batch)
    with exclusive(dest, "structures"):
        run(root, dest)


if __name__ == "__main__":
    main()
