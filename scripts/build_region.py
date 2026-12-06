"""Build a real-terrain region for LostTrail from public data (run once; outputs are committed).

    pip install rasterio pyproj shapely          # only needed for this script, not for the app
    python scripts/build_region.py               # downloads (cached) and builds data/regions/triund

Sources (all public, attribution required, see data/regions/<id>/SOURCES.md):
  * Elevation: Copernicus DEM GLO-30 (30 m, a surface model) - AWS Open Data, Cloud-Optimised GeoTIFF.
  * Land cover: ESA WorldCover 10 m 2021 v200 (CC BY 4.0) - AWS Open Data, Cloud-Optimised GeoTIFF.
  * Trails, roads, streams, water, glaciers, places: OpenStreetMap via the Overpass API (ODbL).

Outputs:
  data/regions/<id>/model.npz       100 m model grid in UTM (what the agent uses)
  data/regions/<id>/region.json     metadata: CRS, grid, anchors, sources, processing notes
  data/regions/<id>/raw/            cached downloads (DEM and land-cover windows, Overpass JSON)
  ui/mapview/region/<id>/           web assets: Terrarium DEM tiles, contours, OSM layers, land-cover image, grid corners
"""
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, label
from shapely.geometry import LineString, Point, Polygon, mapping
import shapely

ROOT = Path(__file__).resolve().parent.parent

REGION = {
    "id": "triund",
    "name": "Triund, Dhauladhar range",
    "admin": "Kangra district, Himachal Pradesh, India",
    "center_lonlat": [76.352, 32.266],
    "size_m": 7500,
    "cell_m": 100,
    "epsg": 32643,                      # WGS 84 / UTM zone 43N
    "base_osm_name": "Galu Devi Mandir",  # search teams start at the Galu Devi trailhead (end of the road)
}
MARGIN_DEG = 0.05                       # extra data around the model square for the rendered map
DEM_URL = ("/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N32_00_E076_00_DEM/"
           "Copernicus_DSM_COG_10_N32_00_E076_00_DEM.tif")
WC_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_N30E075_Map.tif")
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter"]

# LostTrail land-cover classes. 0-2 keep the meaning (and the parameters) of the synthetic model.
LC_OPEN, LC_FOREST, LC_DENSE, LC_BARE, LC_SNOW, LC_BUILT, LC_WATER = 0, 1, 2, 3, 4, 5, 6
WORLDCOVER_TO_LT = {10: LC_FOREST, 20: LC_DENSE, 30: LC_OPEN, 40: LC_OPEN, 50: LC_BUILT, 60: LC_BARE,
                    70: LC_SNOW, 80: LC_WATER, 90: LC_OPEN, 95: LC_FOREST, 100: LC_OPEN}
TRAIL_TAGS = {"path", "footway", "steps", "track", "bridleway", "cycleway", "pedestrian"}
ROAD_TAGS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "service",
             "living_street", "road", "primary_link", "secondary_link", "tertiary_link"}
CLIFF_SLOPE_DEG = 45.0     # 100 m cells whose typical (median 25 m) slope exceeds this are impassable on foot


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def overpass(q, cache):
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last = None
    for attempt in range(3):
        for url in OVERPASS:
            try:
                req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                             headers={"User-Agent": "LostTrail-academic-prototype/0.3"})
                data = json.load(urllib.request.urlopen(req, timeout=240))
                data["_served_by"], data["_retrieved"] = url, date.today().isoformat()
                cache.write_text(json.dumps(data), encoding="utf-8")
                return data
            except Exception as e:  # noqa: BLE001 - try the next mirror
                last = f"{url}: {e}"
                log("  overpass failed:", last[:140])
        time.sleep(10)
    raise RuntimeError(f"All Overpass mirrors failed: {last}")


def read_window(url, bounds, cache, resampling_note):
    """Read a lon/lat window from a remote COG once and cache it as a local GeoTIFF."""
    if not cache.exists():
        log("  downloading window from", url.split("/")[-1])
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
            with rasterio.open(url) as src:
                win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
                data = src.read(1, window=win)
                prof = src.profile.copy()
                prof.update(width=data.shape[1], height=data.shape[0], transform=src.window_transform(win),
                            driver="GTiff", compress="deflate", tiled=False)
                prof.pop("blockxsize", None), prof.pop("blockysize", None)
                with rasterio.open(cache, "w", **prof) as dst:
                    dst.write(data, 1)
    src = rasterio.open(cache)
    log(f"  {cache.name}: {src.width}x{src.height} px, CRS {src.crs}, res {src.res[0]:.6f} ({resampling_note})")
    return src


def main(region=REGION):
    rid = region["id"]
    out = ROOT / "data" / "regions" / rid
    raw = out / "raw"
    web = ROOT / "ui" / "mapview" / "region" / rid
    for d in (raw, web, web / "dem"):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- model grid in UTM (row 0 = north)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{region['epsg']}", always_xy=True)
    to_ll = Transformer.from_crs(f"EPSG:{region['epsg']}", "EPSG:4326", always_xy=True)
    cx, cy = to_utm.transform(*region["center_lonlat"])
    cx, cy = round(cx / 100) * 100, round(cy / 100) * 100
    size, cell = region["size_m"], region["cell_m"]
    n = size // cell
    x0, y1 = cx - size / 2, cy + size / 2
    grid_tf = from_origin(x0, y1, cell, cell)
    corners_utm = [(x0, y1), (x0 + size, y1), (x0 + size, y1 - size), (x0, y1 - size)]
    corners_ll = [to_ll.transform(x, y) for x, y in corners_utm]
    lons, lats = [c[0] for c in corners_ll], [c[1] for c in corners_ll]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    wide = (bbox[0] - MARGIN_DEG, bbox[1] - MARGIN_DEG, bbox[2] + MARGIN_DEG, bbox[3] + MARGIN_DEG)
    log(f"region {rid}: {n}x{n} cells of {cell} m, UTM origin ({x0:.0f}, {y1:.0f}), bbox {np.round(bbox, 4).tolist()}")

    # ---------------------------------------------------------------- downloads (cached)
    dem_src = read_window(DEM_URL, wide, raw / "dem_copernicus_glo30.tif", "Copernicus GLO-30")
    wc_src = read_window(WC_URL, wide, raw / "landcover_worldcover2021.tif", "ESA WorldCover 2021")
    q = f"""[out:json][timeout:180];
(
  way["highway"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  way["waterway"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  way["natural"~"water|glacier"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  relation["natural"~"water|glacier"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  node["natural"~"peak|saddle|cave_entrance|spring|waterfall"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  node["mountain_pass"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  node["place"~"village|hamlet|locality|suburb|town"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  node["tourism"~"camp_site|alpine_hut|wilderness_hut|viewpoint|hotel|guest_house"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
  node["amenity"~"place_of_worship|shelter|cafe|police|hospital|clinic"]({wide[1]},{wide[0]},{wide[3]},{wide[2]});
);
out body geom;"""
    osm = overpass(q, raw / "osm_overpass.json")
    log(f"  OSM: {len(osm['elements'])} elements (served by {osm.get('_served_by')}, retrieved {osm.get('_retrieved')})")

    # ---------------------------------------------------------------- elevation and slope at 25 m, aggregated to 100 m
    fine = 25
    k = cell // fine
    nf = n * k
    elev_f = np.zeros((nf, nf), dtype=np.float32)
    reproject(source=rasterio.band(dem_src, 1), destination=elev_f, dst_transform=from_origin(x0, y1, fine, fine),
              dst_crs=f"EPSG:{region['epsg']}", resampling=Resampling.bilinear)
    if (elev_f <= -100).any() or not np.isfinite(elev_f).all():
        raise RuntimeError("DEM has voids inside the model area")
    gy, gx = np.gradient(elev_f, fine)
    slope_f = np.degrees(np.arctan(np.hypot(gx, gy)))
    blocks = lambda a: a.reshape(n, k, n, k).transpose(0, 2, 1, 3).reshape(n, n, k * k)
    elevation = blocks(elev_f).mean(axis=2)
    slope_mean = blocks(slope_f).mean(axis=2)
    slope_med = np.median(blocks(slope_f), axis=2)

    # ---------------------------------------------------------------- land cover (mode of 10 m pixels in each 100 m cell)
    wc = np.zeros((n, n), dtype=np.uint8)
    reproject(source=rasterio.band(wc_src, 1), destination=wc, dst_transform=grid_tf,
              dst_crs=f"EPSG:{region['epsg']}", resampling=Resampling.mode)
    lc = np.full((n, n), LC_OPEN, dtype=np.int8)
    for code, cls in WORLDCOVER_TO_LT.items():
        lc[wc == code] = cls
    unknown = ~np.isin(wc, list(WORLDCOVER_TO_LT))
    if unknown.any():
        log(f"  warning: {int(unknown.sum())} cells with unknown WorldCover codes {np.unique(wc[unknown]).tolist()} -> open")

    # ---------------------------------------------------------------- OSM features -> geometries (lon/lat) and rasters (UTM)
    proj = lambda g: shapely.transform(g, lambda xy: np.column_stack(to_utm.transform(xy[:, 0], xy[:, 1])))
    lines = {"trail": [], "road": [], "stream": [], "river": [], "bridge": []}
    polys = {"water": [], "glacier": []}
    gj_lines, gj_points, gj_polys = [], [], []
    for e in osm["elements"]:
        t = e.get("tags", {})
        if e["type"] == "way" and "geometry" in e:
            coords = [(p["lon"], p["lat"]) for p in e["geometry"]]
            if len(coords) < 2:
                continue
            hw, ww, nat = t.get("highway"), t.get("waterway"), t.get("natural")
            kind = None
            if hw in TRAIL_TAGS:
                kind = "trail"
            elif hw in ROAD_TAGS:
                kind = "road"
            elif ww in ("river",):
                kind = "river"
            elif ww in ("stream", "canal", "drain", "ditch"):
                kind = "stream"
            closed = coords[0] == coords[-1] and len(coords) >= 4
            if nat in ("water", "glacier") and closed:
                polys["water" if nat == "water" else "glacier"].append(Polygon(coords))
                gj_polys.append({"type": "Feature", "geometry": mapping(Polygon(coords)),
                                 "properties": {"kind": nat, "name": t.get("name", "")}})
                continue
            if kind is None:
                continue
            ls = LineString(coords)
            lines[kind].append(ls)
            if kind in ("trail", "road") and (t.get("bridge") or t.get("ford")):
                lines["bridge"].append(ls)
            gj_lines.append({"type": "Feature", "geometry": mapping(ls),
                             "properties": {"kind": kind, "name": t.get("name", ""), "highway": hw or "",
                                            "sac_scale": t.get("sac_scale", ""), "waterway": ww or "",
                                            "intermittent": t.get("intermittent", "")}})
        elif e["type"] == "node":
            kind = (t.get("natural") or ("pass" if t.get("mountain_pass") else None) or t.get("place")
                    or t.get("tourism") or t.get("amenity"))
            if not kind or not t.get("name"):
                continue
            gj_points.append({"type": "Feature", "geometry": mapping(Point(e["lon"], e["lat"])),
                              "properties": {"kind": kind, "name": t["name"], "ele": t.get("ele", "")}})
        elif e["type"] == "relation" and t.get("natural") in ("water", "glacier"):
            for m in e.get("members", []):
                if m.get("role") == "outer" and m.get("geometry") and len(m["geometry"]) >= 4:
                    c = [(p["lon"], p["lat"]) for p in m["geometry"]]
                    if c[0] == c[-1]:
                        polys["water" if t["natural"] == "water" else "glacier"].append(Polygon(c))

    def burn(geoms, all_touched=True):
        geoms = [proj(g) for g in geoms if not g.is_empty]
        if not geoms:
            return np.zeros((n, n), dtype=bool)
        return rasterize(((g, 1) for g in geoms), out_shape=(n, n), transform=grid_tf, fill=0,
                         all_touched=all_touched, dtype="uint8").astype(bool)

    trail, road = burn(lines["trail"]), burn(lines["road"])
    stream, river = burn(lines["stream"]), burn(lines["river"])
    bridge = burn(lines["bridge"])
    water = burn(polys["water"], all_touched=False)
    glacier = burn(polys["glacier"], all_touched=False)
    lc[glacier] = LC_SNOW
    lc[water] = LC_WATER
    # named mapped routes (for "probability near each route" in the app; overlapping, not exclusive)
    by_name = {}
    for f in gj_lines:
        pr = f["properties"]
        if pr["kind"] == "trail" and pr["name"]:
            by_name.setdefault(pr["name"], []).append(LineString(f["geometry"]["coordinates"]))
    route_names, route_masks = [], []
    for name, geoms in sorted(by_name.items()):
        mask = burn(geoms)
        if mask.sum() >= 3:
            route_names.append(name)
            route_masks.append(mask)

    # ---------------------------------------------------------------- passability, base, reachability
    cliff = (slope_med > CLIFF_SLOPE_DEG) & ~trail & ~road
    passable = ~cliff & (lc != LC_WATER)
    to_cell = lambda lon, lat: (int((y1 - to_utm.transform(lon, lat)[1]) // cell),
                                int((to_utm.transform(lon, lat)[0] - x0) // cell))
    base_pt = next(f for f in gj_points if f["properties"]["name"] == region["base_osm_name"])
    base = to_cell(*base_pt["geometry"]["coordinates"])
    if not passable[base]:
        raise RuntimeError("base cell is not passable")
    lab, _ = label(passable)
    reachable = lab == lab[base]
    log(f"  cells: passable {passable.mean():.1%}, reachable {reachable.mean():.1%}, cliffs {cliff.mean():.1%}, "
        f"trail {trail.mean():.1%}, road {road.mean():.1%}, stream {stream.mean():.1%}, river {river.mean():.1%}, "
        f"water {water.sum()}, glacier {glacier.sum()}")
    log(f"  elevation {elevation.min():.0f}-{elevation.max():.0f} m; slope mean {slope_mean.mean():.1f} deg, "
        f"median-of-cells >{CLIFF_SLOPE_DEG:.0f} deg: {cliff.mean():.1%}")
    lc_names = ["open", "forest", "dense (shrub)", "bare/rock", "snow/ice", "built-up", "water"]
    log("  land cover:", {lc_names[i]: f"{(lc == i).mean():.1%}" for i in range(7) if (lc == i).any()})

    np.savez_compressed(out / "model.npz", elevation=elevation.astype(np.float32), slope_deg=slope_mean.astype(np.float32),
                        slope_median_deg=slope_med.astype(np.float32), landcover=lc, worldcover=wc, trail=trail,
                        road=road, stream=stream, river=river, bridge=bridge, water=water, glacier=glacier,
                        cliff=cliff, passable=passable, reachable=reachable,
                        route_names=np.array(route_names), route_masks=np.array(route_masks, dtype=bool))

    # ---------------------------------------------------------------- anchors (real named places, for labels and the demo)
    def anchor(name):
        f = next((f for f in gj_points if f["properties"]["name"] == name), None)
        if f is None:
            return None
        lon, lat = f["geometry"]["coordinates"]
        r, c = to_cell(lon, lat)
        inside = 0 <= r < n and 0 <= c < n
        return {"name": name, "lonlat": [lon, lat], "cell": [r, c] if inside else None, "kind": f["properties"]["kind"],
                "ele": f["properties"]["ele"]}

    anchors = [a for a in (anchor(x) for x in ("Galu Devi Mandir", "Triund", "Triund Hill", "Triund camp", "Mool Raj Camp-Triund",
                                               "Snowline Cafe", "Laka Temple", "Indrahar Pass", "Dharamkot",
                                               "McLeod Ganj", "Triund Mountain Lodge")) if a]

    # ---------------------------------------------------------------- web assets
    corners = np.zeros((n + 1, n + 1, 2))
    for r in range(n + 1):
        for c in range(n + 1):
            corners[r, c] = to_ll.transform(x0 + c * cell, y1 - r * cell)
    (web / "grid.json").write_text(json.dumps({"n": n, "cell_m": cell, "lon": np.round(corners[..., 0], 6).tolist(),
                                               "lat": np.round(corners[..., 1], 6).tolist()}), encoding="utf-8")
    (web / "cells.json").write_text(json.dumps({
        "elev": np.round(elevation).astype(int).ravel().tolist(), "slope": np.round(slope_mean).astype(int).ravel().tolist(),
        "lc": lc.astype(int).ravel().tolist(), "reach": reachable.astype(int).ravel().tolist(),
        "trail": trail.astype(int).ravel().tolist(), "road": road.astype(int).ravel().tolist(),
        "stream": stream.astype(int).ravel().tolist(), "lc_names": lc_names}), encoding="utf-8")
    feats = [f for f in gj_lines + gj_polys + gj_points]
    (web / "osm.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    write_contours(dem_src, web / "contours.geojson", interval=50)
    write_terrarium_tiles(dem_src, wide, web / "dem", zooms=range(10, 14))   # z13 ~16 m/px, finer than the 30 m DEM
    write_landcover_image(wc_src, wide, web / "landcover.png")

    meta = {
        **{k: v for k, v in region.items()},
        "n": n, "utm_origin_xy": [x0, y1], "bbox_lonlat": [round(v, 6) for v in bbox],
        "wide_bbox_lonlat": [round(v, 6) for v in wide], "corners_lonlat": [[round(a, 6), round(b, 6)] for a, b in corners_ll],
        "base_cell": list(base), "anchors": anchors,
        "landcover_classes": lc_names,
        "sources": {
            "elevation": {"name": "Copernicus DEM GLO-30", "resolution": "1 arc-second (~30 m)",
                          "type": "digital surface model (includes tree canopy and buildings)",
                          "url": "https://registry.opendata.aws/copernicus-dem/",
                          "attribution": "Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus "
                                         "Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European "
                                         "Union and ESA; all rights reserved."},
            "landcover": {"name": "ESA WorldCover 10 m 2021 v200", "resolution": "10 m", "licence": "CC BY 4.0",
                          "url": "https://esa-worldcover.org/",
                          "attribution": "(c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
                                         "(2021) processed by ESA WorldCover consortium"},
            "osm": {"name": "OpenStreetMap", "licence": "ODbL 1.0", "url": "https://www.openstreetmap.org/copyright",
                    "attribution": "(c) OpenStreetMap contributors", "retrieved": osm.get("_retrieved"),
                    "served_by": osm.get("_served_by")},
        },
        "processing": [
            f"Model grid: {n} x {n} cells of {cell} m in EPSG:{region['epsg']} (UTM 43N), row 0 = north.",
            "Elevation: DEM resampled bilinearly to 25 m in UTM; cell elevation = mean of 16 sub-cells.",
            "Slope: from the 25 m elevation; cell slope = mean of 16 sub-cell slopes (used for walking speed).",
            f"Cliffs: cells whose median sub-cell slope exceeds {CLIFF_SLOPE_DEG:.0f} deg are impassable unless a "
            "mapped trail or road crosses them.",
            "Land cover: majority of 10 m WorldCover pixels per cell, mapped to LostTrail classes; OSM glaciers -> "
            "snow/ice, OSM water bodies -> water (impassable).",
            "Trails, roads, streams and rivers: OSM lines burned into cells they touch.",
            "Reachable: cells connected to the base cell (Galu Devi trailhead) through passable cells.",
        ],
        "built": date.today().isoformat(),
    }
    (out / "region.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (web / "region.json").write_text(json.dumps({k: meta[k] for k in ("id", "name", "admin", "n", "cell_m",
                                                                      "bbox_lonlat", "wide_bbox_lonlat",
                                                                      "corners_lonlat", "base_cell", "anchors")}),
                                     encoding="utf-8")
    log("done:", out, web)


def write_contours(src, path, interval=50):
    import contourpy
    z = src.read(1).astype(float)
    z = gaussian_filter(z, 1.2)                 # light smoothing so 30 m pixel noise does not make jagged lines
    h, w = z.shape
    tf = src.transform
    xs = tf.c + (np.arange(w) + 0.5) * tf.a
    ys = tf.f + (np.arange(h) + 0.5) * tf.e
    gen = contourpy.contour_generator(xs, ys, z)
    feats = []
    for lev in range(int(math.ceil(z.min() / interval) * interval), int(z.max()) + 1, interval):
        for line in gen.lines(lev):
            if len(line) < 4:
                continue
            feats.append({"type": "Feature", "geometry": {"type": "LineString",
                                                          "coordinates": np.round(line[::2], 5).tolist()},
                          "properties": {"ele": lev, "index": lev % (interval * 5) == 0}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    log(f"  contours: {len(feats)} lines every {interval} m")


def _tile_bounds_3857(z, x, y):
    s = 2 * math.pi * 6378137 / 2 ** z
    o = math.pi * 6378137
    return (x * s - o, o - (y + 1) * s, (x + 1) * s - o, o - y * s)


def _lonlat_to_tile(lon, lat, z):
    nn = 2 ** z
    x = int((lon + 180) / 360 * nn)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * nn)
    return x, y


def write_terrarium_tiles(src, bounds, folder, zooms):
    """Encode the DEM as Terrarium PNG tiles (Web Mercator) for MapLibre's raster-dem source."""
    count = 0
    for z in zooms:
        xa, ya = _lonlat_to_tile(bounds[0], bounds[3], z)
        xb, yb = _lonlat_to_tile(bounds[2], bounds[1], z)
        for x in range(xa, xb + 1):
            for y in range(ya, yb + 1):
                dst = np.full((256, 256), np.nan, dtype=np.float32)
                l, b, r, t = _tile_bounds_3857(z, x, y)
                reproject(source=rasterio.band(src, 1), destination=dst,
                          dst_transform=from_origin(l, t, (r - l) / 256, (t - b) / 256), dst_crs="EPSG:3857",
                          resampling=Resampling.bilinear, dst_nodata=np.nan)
                if np.isnan(dst).all():
                    continue
                dst = np.where(np.isnan(dst), np.nanmin(dst), dst)
                v = dst + 32768.0
                rgb = np.stack([np.floor(v / 256), np.floor(v) % 256, np.floor((v - np.floor(v)) * 256)], -1)
                (folder / str(z) / str(x)).mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb.astype(np.uint8), "RGB").save(folder / str(z) / str(x) / f"{y}.png", optimize=True)
                count += 1
    log(f"  terrarium tiles: {count} (z{min(zooms)}-{max(zooms)})")


def write_landcover_image(src, bounds, path, px=1600):
    """WorldCover classes as a soft colour image in Web Mercator (for the topographic base map)."""
    to_m = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    l, b = to_m.transform(bounds[0], bounds[1])
    r, t = to_m.transform(bounds[2], bounds[3])
    w = px
    h = int(px * (t - b) / (r - l))
    dst = np.zeros((h, w), dtype=np.uint8)
    reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=from_origin(l, t, (r - l) / w, (t - b) / h),
              dst_crs="EPSG:3857", resampling=Resampling.nearest)
    pal = {10: (78, 112, 74), 20: (140, 138, 86), 30: (176, 178, 120), 40: (196, 184, 128), 50: (168, 160, 150),
           60: (176, 166, 148), 70: (240, 242, 244), 80: (98, 140, 170), 90: (130, 150, 120), 95: (70, 100, 80),
           100: (170, 176, 150)}
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for code, col in pal.items():
        rgb[dst == code] = col
    Image.fromarray(rgb, "RGB").save(path, optimize=True)
    log(f"  land-cover image {w}x{h}")


if __name__ == "__main__":
    sys.exit(main())
