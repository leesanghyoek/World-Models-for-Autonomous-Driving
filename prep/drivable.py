"""Mặt đường được chạy (drivable area) từ bản đồ nuPlan (map.gpkg) → lưới quanh xe.

Theo nuplan-devkit: DRIVABLE_AREA = roadblock (lane_groups_polygons) + roadblock connector (lane_group_connectors)
+ carpark_areas. Toạ độ trong gpkg được đổi sang hệ UTM ghi ở lớp `meta` (khoá projectedCoordSystem), giống GPKGMapsDB.
Cần geopandas + shapely 2 (Kaggle có sẵn). Hàm check_alignment() kiểm tra xe có nằm trên mặt đường không trước khi dùng.
"""
import glob
import os

import numpy as np

from .labels import RN, RRES, RX0, RY1, rasterize
from .meta import to_global, to_local

LAYERS = ("lane_groups_polygons", "lane_group_connectors", "carpark_areas")
ALIAS = {"las_vegas": "us-nv-las-vegas-strip", "boston": "us-ma-boston",
         "pittsburgh": "us-pa-pittsburgh-hazelwood", "singapore": "sg-one-north"}


def find_gpkg(map_root, location):
    """map_root chứa các thư mục kiểu us-nv-las-vegas-strip/9.15.1915/map.gpkg."""
    loc = ALIAS.get(location, location)
    cands = sorted(glob.glob(os.path.join(map_root, "**", "map.gpkg"), recursive=True))
    for p in cands:
        if loc in p.split(os.sep):
            return p
    for p in cands:
        if loc and loc.replace("_", "-") in p:
            return p
    return None


class DrivableMaps:
    def __init__(self, map_root, locations):
        import geopandas as gpd
        from shapely.strtree import STRtree
        self.geoms, self.tree, self.path = {}, {}, {}
        for loc in sorted({l for l in locations if l}):
            p = find_gpkg(map_root, loc)
            self.path[loc] = p
            if p is None:
                print(f"[bản đồ] không thấy map.gpkg cho '{loc}' → cảnh ở đây không có DAC/mặt đường")
                continue
            try:
                meta = gpd.read_file(p, layer="meta")
                crs = meta[meta["key"] == "projectedCoordSystem"]["value"].iloc[0]
            except Exception as e:  # noqa: BLE001
                print(f"[bản đồ] {loc}: không đọc được lớp meta ({e}) → giữ toạ độ gốc")
                crs = None
            gs = []
            for layer in LAYERS:
                try:
                    g = gpd.read_file(p, layer=layer)
                except Exception as e:  # noqa: BLE001
                    print(f"[bản đồ] {loc}: thiếu lớp {layer} ({e})")
                    continue
                if crs is not None:
                    g = g.to_crs(crs)
                gs += [x for x in g.geometry if x is not None and not x.is_empty]
            if not gs:
                continue
            self.geoms[loc] = gs
            self.tree[loc] = STRtree(gs)
            print(f"[bản đồ] {loc}: {len(gs)} đa giác từ {p}")

    def raster(self, location, origin):
        """origin = (x, y, θ) toàn cục của xe lúc t → lưới bool [RN, RN] hoặc None."""
        from shapely.geometry import Polygon
        if location not in self.tree:
            return None
        win = np.array([[RX0, RY1], [RX0 + RN * RRES, RY1], [RX0 + RN * RRES, RY1 - RN * RRES], [RX0, RY1 - RN * RRES]])
        wg = to_global(origin, np.c_[win, np.zeros(4)])[:, :2]
        idx = self.tree[location].query(Polygon(wg))
        polys = []
        for i in idx:
            g = self.geoms[location][int(i)]
            for poly in getattr(g, "geoms", [g]):
                if poly.geom_type != "Polygon":
                    continue
                ext = np.asarray(poly.exterior.coords)[:, :2]
                holes = [np.asarray(h.coords)[:, :2] for h in poly.interiors]
                f = lambda a: to_local(origin, np.c_[a, np.zeros(len(a))])[:, :2]  # noqa: E731
                polys.append((f(ext), [f(h) for h in holes]))
        return rasterize(polys)


def check_alignment(maps, records, n=300):
    """Tỉ lệ cảnh mà tâm xe lúc t nằm trên mặt đường. Đúng hệ toạ độ thì phải > 0.9."""
    from .labels import lookup
    ok, tot = 0, 0
    for r in records[:: max(1, len(records) // n)]:
        R = maps.raster(r["map"], r["origin"])
        if R is None:
            continue
        tot += 1
        ok += bool(lookup(R, np.array([[1.46, 0.0]]))[0])
    return ok / max(tot, 1), tot
