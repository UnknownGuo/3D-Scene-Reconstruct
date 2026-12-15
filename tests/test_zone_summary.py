import copy
import numpy as np
from PIL import Image
import pytest

from scratch.m3.qa import zone_summary as z, surface_audit as sa


def toy():
    grid = dict(x0=-2.0, y0=-2.0, step=0.5, nx=8, ny=8)
    reg = np.ones((8, 8), dtype="u1")
    reg[0, :] = 0
    reg[:2, 1:3] = 2
    reg[3:6, 2:6] = 7
    reg[-1, :] = 5
    reg[-1, 0] = 3
    lab = np.arange(64, dtype=np.uint8).reshape(8, 8) % 9
    ev = np.where((lab == 0) | (lab == 8), 0, 1 + (lab % 2)).astype("u1")
    h = np.full(reg.shape, np.nan)
    h[2, 3] = 14
    expected = sa.group(sa.tally(reg.ravel(), lab.ravel(), ev.ravel()) * 0.25)
    totals = z.regions(lab, ev, reg, 0.25, expected)
    return grid, reg, lab, ev, h, totals, dict(tile_m=4, band_m=0.5, partial_below=0.25)


def test_footprint_partition_including_negative_tiles():
    data = toy()
    _, reg, lab, ev, h, reg_total, opts = data
    p = z.partition(*data)
    assert p["counts"] == dict(total=4, partial=4)
    assert {tuple(row["tile"]) for row in p["records"]} == {
        (-1, -1),
        (-1, 0),
        (0, -1),
        (0, 0),
    }
    assert (
        sum(row["total"] for row in p["records"])
        == ((reg == 1) | (reg == 5)).sum() * 0.25
    )
    assert reg_total["C"]["total"] - reg_total["EC"]["total"] == 1
    assert reg_total["E"]["total"] > reg_total["semantic"]["total"]
    assert p["rankings"]["larger"]["most_missing_m2"] is None
    assert p["rankings"]["all"]["building_p95_m"]["value"] == 14
    assert sum(row["building_height_support_m2"] for row in p["records"]) == 0.25
    for k in z.KEYS:
        assert sum(r[k] for r in p["records"]) == reg_total["outside"][k]


def test_boundary_strips_do_not_double_count_corners():
    grid, reg, lab, ev, h, areas, opts = toy()
    d = z.partition(grid, reg, lab, ev, h, areas, opts)
    y, x = np.indices(reg.shape)
    dd = np.minimum(abs(x - 3.5), abs(y - 3.5)) * 0.5
    for k, hit in [("boundary", dd < 0.5), ("control", (dd >= 0.5) & (dd < 1))]:
        mask = hit & np.isin(reg, [1, 5])
        assert d["strips"][k]["total"] == mask.sum() * 0.25
        assert d["strips"][k]["unknown"] == ((lab == 0) & mask).sum() * 0.25


def test_no_core_or_area_drift():
    areas = toy()[-2]
    wrong = copy.deepcopy(areas)
    wrong["EC"]["classes"][1] += 0.25
    with pytest.raises(ValueError, match="footprint"):
        z.validate(areas, wrong)
    with pytest.raises(ValueError, match="partition"):
        z.validate(wrong, wrong)
    data = toy()
    data[-2]["outside"]["total"] += 0.25
    with pytest.raises(ValueError, match="omission"):
        z.partition(*data)


def test_no_data_fabricated_if_no_periphery():
    grid, reg, lab, ev, h, areas, opt = toy()
    reg[:] = 3
    a = sa.group(sa.tally(reg.ravel(), lab.ravel(), ev.ravel()) * 0.25)
    d = z.partition(grid, reg, lab, ev, h, a, opt)
    assert not d["records"]
    assert all(v is None for v in d["rankings"]["all"].values())


def test_hit_zero_and_white_missing_are_distinct(tmp_path):
    f = np.array([[0, 1], [-1, 2]])
    lab, ev = z.raster(f, np.array([0, 1, 2]), np.array([0, 1, 2]))
    assert lab.tolist() == [[0, 1], [8, 2]]
    assert ev.tolist() == [[0, 1], [0, 2]]
    pal = [[i, 0, 0] for i in range(8)]
    fn = tmp_path / "sky.png"
    reg = np.array([[1, 1], [1, 1]], dtype="u1")
    assert z.write_map(fn, reg, lab, pal, "E")["counts"] == [1, 1, 1, 0, 0, 0, 0, 0, 1]
    with Image.open(fn) as img:
        assert np.array(img).tolist() == [
            [[255, 255, 255], [2, 0, 0]],
            [[0, 0, 0], [1, 0, 0]],
        ]
    reg[1, 1] = 0
    z.write_map(fn, reg, lab, pal, "E")
    with Image.open(fn) as img:
        assert img.getpixel((1, 0)) == (255, 255, 255)
    pal[1] = [255] * 3
    with pytest.raises(ValueError, match="palette"):
        z.write_map(fn, reg, lab, pal, "E")


@pytest.mark.parametrize(
    "face,lab,ev",
    [(3, 1, 2), (-2, 1, 2), (0, 0, 2), (0, 8, 1), (0, 3, 0), (0, 4, 3), (0, 1.5, 1)],
)
def test_invalid_first_hits(face, lab, ev):
    with pytest.raises(ValueError):
        z.raster(np.array([[face]]), np.array([lab]), np.array([ev]))


@pytest.mark.parametrize(
    "width,band,cut",
    [(100, 0, 0.5), (4, 1, 0.1), (0, 0.5, 0.1), (50, 0.5, 1.1), (np.nan, 0.5, 0.2)],
)
def test_invalid_audit_options(width, band, cut):
    with pytest.raises(ValueError):
        z.options(dict(tile_m=width, band_m=band, partial_below=cut), 0.5)
