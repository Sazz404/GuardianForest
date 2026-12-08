"""
Where the input arrays come from.
MODE "synthetic": a made-up 200x200 forest scene (no downloads needed).
MODE "real":      four GeoTIFF files you put in the data/ folder.
"""
import os
import numpy as np

# Area shown on the map (west, south, east, north) in degrees.
DEMO_BBOX = (-63.10, -10.10, -63.00, -10.00)
SIZE = 200
rng_seed = 42


def make_synthetic():
    rng = np.random.default_rng(rng_seed)
    shape = (SIZE, SIZE)

    # Baseline: healthy forest. NDVI ~0.8, SAR VH backscatter ~ -14 dB (with noise)
    ndvi_b = 0.80 + rng.normal(0, 0.03, shape)
    sar_b = -14.0 + rng.normal(0, 0.7, shape)
    ndvi_a, sar_a = ndvi_b.copy(), sar_b.copy()
    truth = np.zeros(shape, bool)

    def box(r0, r1, c0, c1):
        m = np.zeros(shape, bool)
        m[r0:r1, c0:c1] = True
        return m

    # 1) REAL deforestation (3 patches): vegetation gone AND radar changed
    for (r0, r1, c0, c1) in [(30, 60, 40, 80), (120, 150, 130, 170), (70, 95, 140, 165)]:
        m = box(r0, r1, c0, c1)
        ndvi_a[m] = 0.20 + rng.normal(0, 0.05, m.sum())
        sar_a[m] = -19.0 + rng.normal(0, 0.8, m.sum())
        truth |= m

    # 2) DECOY A: heavy rain / wet soil -> radar changes, vegetation unchanged
    m = box(150, 185, 20, 70)
    sar_a[m] = -18.0 + rng.normal(0, 0.8, m.sum())

    # 3) DECOY B: haze / seasonal browning -> NDVI drops, radar unchanged
    m = box(10, 40, 130, 185)
    ndvi_a[m] = 0.35 + rng.normal(0, 0.05, m.sum())

    return ndvi_b, ndvi_a, sar_b, sar_a, truth, DEMO_BBOX


def load_real(folder="data"):
    """Read 4 single-band GeoTIFFs on the SAME grid, in lon/lat (EPSG:4326):
       ndvi_before.tif, ndvi_after.tif, sar_before.tif, sar_after.tif
       (SAR values must already be in dB)."""
    import rasterio
    names = ["ndvi_before", "ndvi_after", "sar_before", "sar_after"]
    arrays = []
    bounds = None
    for n in names:
        with rasterio.open(os.path.join(folder, n + ".tif")) as f:
            arrays.append(f.read(1).astype("float32"))
            bounds = f.bounds
    bbox = (bounds.left, bounds.bottom, bounds.right, bounds.top)
    return arrays[0], arrays[1], arrays[2], arrays[3], None, bbox


def get_data(mode="synthetic"):
    return make_synthetic() if mode == "synthetic" else load_real()
