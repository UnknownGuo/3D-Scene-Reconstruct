"""Order-dependent placement of building envelopes, trees and road vehicles."""

import shutil

import numpy as np

from coreio import load, save
from ..layers import assign_materials as assign_materials


def place_trees(trees, land, built, seat):
    """Keep rejected trees as candidates and record why ground contact failed."""
    corners = seat.corners(land)
    for tree in trees:
        xy = np.array(tree["center"])
        cell = tuple(np.floor(xy[::-1] * 2).astype(int))
        if land["src"][cell] == 0 or built[cell] or land["w"][cell] > 0:
            tree.update(status="candidate", review="unverified ground")
            continue
        height = float(seat.contact(corners, xy[None])[0])
        if height < tree["top"] - 0.80:
            tree.update(
                bottom=height, lower=np.clip(tree["lower"], height + 0.08, tree["top"] - 0.5)
            )
        else:
            tree.update(status="candidate", review="conflicting ground height")


def envelopes(key, out, grid, operators, seat):
    """Freeze the building footprint before positioning trees and aligning cars."""
    operators.ob.run(key)
    shutil.copyfile(out / "buildings.json", out / "buildings.initial.json")
    operators.ridge.build(key)
    operators.facade.run(key)
    built = np.load(out / "built.npy")
    _, land, masks = operators.ob.data(key)
    trees = operators.ob.trees(key, grid, land, masks, built)
    place_trees(trees, land, built, seat)
    save(out / "trees.json", trees)

    operators.cars.run(key)
    if load(out / "vehicles.json"):
        operators.align.run(key)
    return built


def reseat_vehicles(key, out, land, built, transport):
    path = out / "vehicles.json"
    if load(path):
        shutil.copyfile(path, out / "vehicles.before.json")
        save(path, transport.reseat(key, land, built))
