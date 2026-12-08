
"""Turn a True/False mask into GeoJSON (polygons + centre points)."""
import numpy as np
from scipy import ndimage


def mask_to_geojson(mask, bbox):
    west, south, east, north = bbox
    h, w = mask.shape
    dx, dy = (east - west) / w, (north - south) / h
    labels, n = ndimage.label(mask)
    feats = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        r, c = sl
        region = labels[sl] == i
        px = int(region.sum())
        # outline = bounding rectangle of the patch (simple, good for a demo)
        x0, x1 = west + c.start * dx, west + c.stop * dx
        y1, y0 = north - r.start * dy, north - r.stop * dy
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        feats.append({"type": "Feature",
                      "geometry": {"type": "Polygon", "coordinates": [poly]},
                      "properties": {"id": i, "pixels": px,
                                     "area_ha": round(px * 0.01, 2)}})  # 10 m pixel = 0.01 ha
        feats.append({"type": "Feature",
                      "geometry": {"type": "Point",
                                   "coordinates": [(x0 + x1) / 2, (y0 + y1) / 2]},
                      "properties": {"id": i, "kind": "alert point"}})
    return {"type": "FeatureCollection", "features": feats}