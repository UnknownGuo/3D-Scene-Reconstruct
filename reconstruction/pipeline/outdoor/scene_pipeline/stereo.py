"""One serialized COLMAP stereo command for the producer and the prefetcher."""
from .receipts import successful
from coreio import require


def command(binary, model, iterations, samples):
    # Preserve the dense runner's GPU index, geometric consistency and 4 GB cache.
    return [
        str(binary), "patch_match_stereo", "--workspace_path", str(model),
        "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.geom_consistency", "1",
        "--PatchMatchStereo.cache_size", "4", "--PatchMatchStereo.num_iterations", str(iterations),
        "--PatchMatchStereo.num_samples", str(samples),
    ]


def check_terminal(events, expected):
    require(events and all(isinstance(row, dict) for row in events), "invalid stereo history")
    last = events[-1]
    require(successful(last) and last.get("cmd") == expected,
            "stereo not finished successfully for this job")
