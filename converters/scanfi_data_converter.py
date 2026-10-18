import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import xy
from rasterio.warp import transform

def aggregate_to_10km_grid_save_csv():
    path = "SCANFI_att_biomass_2025_v2_20260119.tif"
    factor = 333  # 30 m x 333 ≈ 10 km cells

    with rasterio.open(path) as src:
        print(src.crs, src.res, src.width, src.height, src.nodata)  # quick inspection
        h, w = src.height // factor, src.width // factor
        data = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True)
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        crs = src.crs

    mask = np.ma.getmaskarray(data)
    rows, cols = np.nonzero(~mask)  # skip no-data cells
    xs, ys = xy(tr, rows, cols)  # cell centres in map units
    lon, lat = transform(crs, "EPSG:4326", xs, ys)  # convert to lat/lon

    df = pd.DataFrame({"lon": lon, "lat": lat, "biomass": data[rows, cols]})
    df.to_csv("biomass_10km.csv", index=False)
    print(df.head(), len(df))

def extract_values_at_fire_locations():
    fires = pd.read_csv("fires.csv")

    with rasterio.open("SCANFI_att_biomass_2025_v2_20260119.tif") as src:
        xs, ys = transform("EPSG:4326", src.crs, fires["lon"].tolist(), fires["lat"].tolist())
        fires["biomass"] = [v[0] for v in src.sample(zip(xs, ys))]

    fires.to_csv("fires_with_biomass.csv", index=False)