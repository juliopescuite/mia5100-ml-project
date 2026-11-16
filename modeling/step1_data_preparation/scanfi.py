# +============================================================+
# |                    University of Ottawa                    |
# | MIA5100 - Foundations and Applications of Machine Learning |
# +------------------------------------------------------------+
# |                        Team Members                        |
# +------------------------------------------------------------+
# | Guilherme Soares Jardim                                    |
# | Gustavo De Faro Orlando                                    |
# | Julio Cesar Pescuite Goncalves Batista                     |
# | Kulbir Singh                                               |
# | Suyash Sinha                                               |
# +============================================================+

"""SCANFI forest-fuel rasters (30 m, Canada Lambert) aggregated onto the ERA5-Land grid.

Output CSV, one row per 0.1 degree grid cell inside Canada:
    lat, lon, biomass (t/ha), black_spruce_pct (% crown cover), forest_cover_pct, n_pixels

Source: https://open.canada.ca/data/en/dataset/18e6a919-53fd-41ce-b4e2-44a9707c52dc
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from modeling.config import FUEL_GRID_CSV, PROCESSED_DIR, SCANFI_DIR
from modeling.geo_utils import era5_axes, nearest_grid_index

LAYERS = {
    "biomass": "SCANFI_att_biomass_*.tif",               # above-ground biomass, t/ha
    "black_spruce_pct": "SCANFI_spsCC_blackSpruce_*.tif",  # % of crown cover that is black spruce
}
FORESTED_BIOMASS = 10.0     # t/ha; a sub-pixel at or above this counts as forest (burnable fuel)
ROWS_PER_CHUNK = 400        # raster rows re-projected at a time (keeps memory flat)


def _overview_pixels(path):
    """Yield (lat, lon, value) chunks for every valid pixel of the raster's first overview.

    SCANFI ships a .tif.ovr overview at 1/16 resolution (480 m pixels). Reading it instead
    of the 30 m raster turns ~21 billion pixels into ~83 million, which is still ~400
    samples per 10 km cell - plenty for a cell average.
    """
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(path, overview_level=0) as src:
        nodata = src.nodata
        for top in range(0, src.height, ROWS_PER_CHUNK):
            n_rows = min(ROWS_PER_CHUNK, src.height - top)
            window = rasterio.windows.Window(0, top, src.width, n_rows)
            block = src.read(1, window=window)
            rows, cols = np.nonzero(block != nodata)
            if len(rows) == 0:
                continue
            # pixel centre in projected metres: affine transform of (col + 0.5, row + 0.5)
            x, y = src.transform * (cols + 0.5, top + rows + 0.5)
            lon, lat = transform(src.crs, "EPSG:4326", x, y)     # Lambert -> WGS84 degrees
            yield np.asarray(lat), np.asarray(lon), block[rows, cols].astype("float64")


def _aggregate_layer(path, n_lat, n_lon, lat_axis, lon_axis):
    """Sum, count and forested-count of a raster's pixels per ERA5-Land cell."""
    total = np.zeros(n_lat * n_lon)
    count = np.zeros(n_lat * n_lon)
    forested = np.zeros(n_lat * n_lon)
    for lat, lon, values in _overview_pixels(path):
        yi, ok_y = nearest_grid_index(lat, lat_axis)
        xi, ok_x = nearest_grid_index(lon, lon_axis)
        keep = ok_y & ok_x
        cell = yi[keep] * n_lon + xi[keep]                   # flat cell index
        # bincount adds up every pixel that falls into the same cell in one vectorised pass
        total += np.bincount(cell, weights=values[keep], minlength=total.size)
        count += np.bincount(cell, minlength=count.size)
        forested += np.bincount(cell, weights=(values[keep] >= FORESTED_BIOMASS),
                                minlength=forested.size)
    return total, count, forested


def build_fuel_grid_csv(delete_source=False):
    """Aggregate every SCANFI layer to the ERA5-Land grid and write FUEL_GRID_CSV.

    Cell value = mean of the valid sub-pixels inside the cell; forest_cover_pct = share of
    biomass sub-pixels with at least FORESTED_BIOMASS t/ha. Cells without any SCANFI pixel
    (ocean, USA, Greenland) are left out, so the file doubles as a Canada land mask.
    """
    lat_axis, lon_axis = era5_axes()
    n_lat, n_lon = len(lat_axis), len(lon_axis)
    grid_lat, grid_lon = np.meshgrid(lat_axis, lon_axis, indexing="ij")
    df = pd.DataFrame({"lat": grid_lat.ravel(), "lon": grid_lon.ravel()})
    sources = []
    for name, pattern in LAYERS.items():
        path = next(SCANFI_DIR.glob(pattern))
        sources.append(path)
        print(f"  aggregating {path.name} ...")
        total, count, forested = _aggregate_layer(path, n_lat, n_lon, lat_axis, lon_axis)
        with np.errstate(invalid="ignore", divide="ignore"):
            df[name] = total / count                         # NaN where count == 0
            if name == "biomass":
                df["forest_cover_pct"] = 100 * forested / count
                df["n_pixels"] = count.astype(int)
    df = df.dropna(subset=list(LAYERS), how="all")
    df = df.round({"biomass": 1, "black_spruce_pct": 1, "forest_cover_pct": 1})
    df.to_csv(FUEL_GRID_CSV, index=False)

    if delete_source:
        for path in sources:
            path.unlink()
            path.with_name(path.name + ".ovr").unlink(missing_ok=True)
        for old_cache in PROCESSED_DIR.glob("static_fuel_grid.parquet"):
            old_cache.unlink()
    return FUEL_GRID_CSV


@lru_cache(maxsize=1)
def load_fuel_grid():
    """Fuel grid as a DataFrame indexed by (lat, lon); raises if it has not been built."""
    if not FUEL_GRID_CSV.exists():
        raise FileNotFoundError(f"{FUEL_GRID_CSV.name} is missing; run "
                                f"`python -m modeling convert --datasets scanfi`")
    return pd.read_csv(FUEL_GRID_CSV).set_index(["lat", "lon"])


def fuel_grids(lat_axis, lon_axis):
    """Fuel columns as 2-D arrays aligned with a (lat, lon) grid (NaN outside Canada)."""
    fuel = load_fuel_grid()
    full = pd.MultiIndex.from_product([np.round(lat_axis, 2), np.round(lon_axis, 2)])
    return {c: fuel[c].reindex(full).to_numpy().reshape(len(lat_axis), len(lon_axis))
            for c in ["biomass", "black_spruce_pct", "forest_cover_pct"]}
