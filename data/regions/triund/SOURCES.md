# Triund region — data sources and attribution

Built by `scripts/build_region.py` (processing steps are recorded in `region.json`). Raw downloads are cached in
`raw/` so the region can be rebuilt offline.

| File | Source | Licence / attribution |
|---|---|---|
| `raw/dem_copernicus_glo30.tif` | Copernicus DEM GLO-30, tile N32 E076, window around the region (AWS Open Data: `copernicus-dem-30m`) | Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. |
| `raw/landcover_worldcover2021.tif` | ESA WorldCover 10 m 2021 v200, tile N30E075 (AWS Open Data: `esa-worldcover`) | CC BY 4.0. © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. |
| `raw/osm_overpass.json` | OpenStreetMap via the Overpass API, retrieved 6 December 2026 | ODbL 1.0. © OpenStreetMap contributors (https://www.openstreetmap.org/copyright). |
| `model.npz` | derived 100 m model grid (UTM zone 43N) | derived from the three sources above |
| `../../../ui/mapview/region/triund/*` | derived web assets (DEM tiles, contours, OSM layers, land-cover image, grid) | derived from the three sources above |

* The DEM is a surface model: elevations include tree canopy and buildings.
* OSM data is community-mapped; completeness and accuracy in this area were not verified in the field.
* The missing person, the search outcomes and the demonstration mission are simulated, not real incidents.
* Optional current conditions come from Open-Meteo (https://open-meteo.com, CC BY 4.0), queried only when the user
  presses *Use current conditions here*; only the coordinates of the last-seen point are sent.
* MapLibre GL JS 4.7.1 is bundled in `ui/mapview/vendor/` under its BSD-3-Clause licence (`LICENSE.txt`).
