"""Artifact contracts shared by stage producers, consumers and receipt checks."""

# The sparse directory expands to the exact solver inventory at publication.
SPARSE_OUTPUTS = ("features.json", "matches.json", "matches.db", "models.json", "sparse")

MAP_INPUTS = (
    "grid.npz",
    "plane.npz",
    "water.npz",
    "water.json",
    "domain.json",
    "evidence.json",
    "semantic_votes.npz",
)
STRUCTURE_OUTPUTS = (
    "structure.json",
    "source.json",
    "assembly/Scene.blend",
    "assembly/Scene.ui.json",
    "assembly/qa.json",
    "assembly/land.npz",
    "assembly/render.npz",
    "assembly/solids.npz",
    "assembly/inventory.json",
    "diagnostics/health.json",
)
