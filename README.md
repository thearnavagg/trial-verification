# Trial Mapping

A standalone Python pipeline that assesses whether a candidate route on HERE Maps
corresponds to mapped and observable geographic evidence.

The result is an expert-review aid—not an automated approval. For each ticket, it
returns **Accept**, **Reject**, or **Manual review**, together with confidence,
reasons, and supporting geospatial evidence.

![Example route overview](runs/A/overview.png)

## What it checks

The pipeline combines five evidence stages:

| Stage | Evidence | Result |
|---|---|---|
| 1. Route extraction | Reads red/yellow GeoJSON features and validates route geometry | Candidate length, segments, gaps, and CRS |
| 2. Mapped references | Uses OpenStreetMap, a supplied GeoJSON file, or no map reference | Nearby mapped lines and fetch status |
| 2b. Satellite imagery | Retrieves recent Sentinel-2 L2A imagery from Microsoft Planetary Computer | RGB, metadata, route overlay, and retrieval status |
| 3. Map matching | Measures distance and direction between the candidate and mapped lines | Coverage, longest continuous match, and unmatched sections |
| 4. Terrain verification | Checks image alignment and tests for a linear feature beneath the route | Alignment residual, terrain score, and canopy estimate |
| 5. Recommendation | Applies configurable decision rules | Accept / Reject / Manual review and reasons |

The red route is the candidate being evaluated. A yellow route is informational
and is not treated as the sole reference.

## Quick start

### 1. Create a Python environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Run the offline demo

Generate synthetic tickets:

```bash
python scripts\make_demo_data.py
```

Run one demo:

```bash
python -m trial_mapping.hm_route_poc ^
  --geojson data\demo_cases\A_valid_mapped\Map_Routes.geojson ^
  --visible data\demo_cases\A_valid_mapped\Map_01_Routes_Visible.png ^
  --hidden data\demo_cases\A_valid_mapped\Map_02_Routes_Hidden.png ^
  --reference file ^
  --reference-file data\demo_cases\A_valid_mapped\reference_trails.geojson ^
  --out runs\A_valid_mapped ^
  --no-satellite
```

The demo cases cover:

| Case | Scenario | Default expectation |
|---|---|---|
| `A_valid_mapped` | Candidate follows a mapped trail visible in terrain imagery | Accept |
| `B_valid_unmapped` | No mapped trail; terrain imagery may show a line | Manual review |
| `C_invalid_dense_forest` | Dense-canopy scenario | Manual review |
| `D_invalid_open_ground` | Open-ground scenario | Manual review / Reject, depending on evidence |
| `E_partial_match` | Candidate only partially follows a reference line | Manual review |

Demo expectations are generated in each case's `expected.txt`. Demo data is
synthetic and validates pipeline behavior; it does not measure real-world accuracy.

### 3. Analyze a real ticket

With a HERE route export and two map screenshots:

```bash
python -m trial_mapping.hm_route_poc ^
  --geojson data\sample_inputs\Map_Routes.geojson ^
  --visible "data\sample_inputs\image marked.jpeg" ^
  --hidden "data\sample_inputs\image hidden.jpeg" ^
  --out runs\TICKET_123 ^
  --ticket-id TICKET_123
```

By default, map references are loaded from OpenStreetMap and Sentinel-2 imagery
is retrieved automatically. Both external sources require internet access.

If the HERE application exposes the screenshot bounds, provide them for more
reliable georeferencing:

```bash
python -m trial_mapping.hm_route_poc ^
  --geojson data\sample_inputs\Map_Routes.geojson ^
  --visible "data\sample_inputs\image marked.jpeg" ^
  --hidden "data\sample_inputs\image hidden.jpeg" ^
  --image-bounds WEST SOUTH EAST NORTH ^
  --out runs\TICKET_123
```

Bounds use `longitude,latitude` order:
`west south east north`.

### 4. Enter coordinates directly

Pass longitude/latitude pairs separated by semicolons:

```bash
python -m trial_mapping.hm_route_poc ^
  --coordinates "15.766554,47.875134;15.766527,47.874895;15.766491,47.874679" ^
  --out runs\coordinate_route
```

The script creates `coordinates_route.geojson` inside the output directory and
then runs the normal analysis. Running without `--geojson` or `--coordinates`
also prompts for coordinate input when standard input is interactive.

## Reference data

### OpenStreetMap

```bash
python -m trial_mapping.hm_route_poc --geojson data\sample_inputs\Map_Routes.geojson --reference osm
```

The default OSMnx query searches for highway features around the candidate route.
The search buffer defaults to the candidate route's total length and can be
changed with `aoi_buffer_m` in a JSON configuration file.

The request timeout is 180 seconds by default:

```bash
python -m trial_mapping.hm_route_poc --geojson data\sample_inputs\Map_Routes.geojson --osm-timeout 300
```

If OSM data is unavailable, the result records it as **unavailable** rather than
as proof that no mapped feature exists.

### A local GeoJSON export

```bash
python -m trial_mapping.hm_route_poc ^
  --geojson data\sample_inputs\Map_Routes.geojson ^
  --reference file ^
  --reference-file data\sample_inputs\reference_trails.geojson ^
  --out runs\local_reference
```

The local file may contain a HERE/OSM route export or another mapped-line dataset.

### Skip external services

```bash
python -m trial_mapping.hm_route_poc ^
  --geojson data\sample_inputs\Map_Routes.geojson ^
  --reference none ^
  --no-satellite ^
  --out runs\offline
```

This mode is useful for fully offline map-only or geometry-only testing.

## Sentinel-2 imagery

By default, the pipeline queries the public Microsoft Planetary Computer
Sentinel-2 L2A catalog for the latest suitable scene from the previous two years.
No API key is required.

Use these options to tune retrieval:

| Option | Default | Purpose |
|---|---:|---|
| `--satellite-start-date YYYY-MM-DD` | Two years ago | Earliest acquisition |
| `--satellite-end-date YYYY-MM-DD` | Today | Latest acquisition |
| `--satellite-max-cloud` | `20` | Maximum scene cloud percentage |
| `--satellite-margin-m` | `1000` | Route buffer in metres |
| `--satellite-tile-size-km` | `20` | Maximum STAC search-tile size |

Imagery is separate from map matching and does not automatically change the
route-matching score. Sentinel-2 is 10 m/pixel, so narrow trails may not be
visible. Scene-level cloud filtering also cannot guarantee that every pixel is
cloud-free. Retrieval failures are written to `result.json`; the remaining
analysis continues.

Downloaded imagery is cached for 24 hours in the OS user cache.

## Decision rules

The default thresholds are placeholders stored in `Config` and should be
calibrated against expert decisions.

- **Accept (high)**: strong map match plus agreeing imagery.
- **Accept (medium)**: strong map match with inconclusive or unavailable imagery.
- **Accept (low)**: strong terrain evidence only, enabled by `--allow-terrain-accept`.
- **Reject (medium)**: available map data, no line within 50 m of the route,
  usable imagery, no dense canopy, and no line feature under the route.
- **Manual review**: partial matches, unavailable or conflicting evidence,
  failed alignment, dense canopy, or all other uncertainty.

Enable the terrain-only accept mode explicitly:

```bash
python -m trial_mapping.hm_route_poc --geojson data\sample_inputs\Map_Routes.geojson --allow-terrain-accept
```

Override thresholds with a JSON file:

```json
{
  "aoi_buffer_m": 500,
  "osm_timeout_s": 300,
  "osm_highway_tags": ["track", "path", "footway"],
  "map_strong_coverage": 0.8,
  "map_strong_longest_run": 0.6,
  "allow_terrain_only_accept": false
}
```

```bash
python -m trial_mapping.hm_route_poc --geojson data\sample_inputs\Map_Routes.geojson --config thresholds.json
```

Unknown keys are rejected. Valid keys and placeholder values are listed in the
`Config` dataclass in `trial_mapping\hm_route_poc.py`.

## Output files

Each ticket is written to `--out`:

| File | Contents |
|---|---|
| `result.json` | Full evidence, configuration, input hashes, and recommendation |
| `overview.png` | Candidate route and mapped reference lines |
| `red_sections.geojson` | Matched and unmatched sections of the candidate |
| `reference_trails_used.geojson` | Reference lines considered by the matching stage |
| `terrain_check.png` | Alignment, terrain controls, and canopy/ridge evidence |
| `satellite_rgb.tif` | Georeferenced Sentinel-2 RGB composite |
| `satellite_rgb.png` | Sentinel-2 RGB preview |
| `satellite_metadata.json` | Acquisition, cloud, CRS, resolution, and missing-tile details |
| `satellite_overlay.png` | Candidate and reference lines over satellite imagery |

The default review log is `../review_log.csv` relative to `--out`. Use
`--review-log` to select another CSV. It contains blank expert fields for
human decisions and review notes.

## Important limitations

- **Demo data is not validation data.** It demonstrates control-flow and intended
  outputs, not accuracy on real HERE terrain.
- **Terrain evidence means a linear feature is visible beneath the route.** It can
  be a road edge, fence, stream, or another unrelated line—not necessarily a
  walking trail.
- **A mapped road is not proof of trail walkability.** Inspect highway type, name,
  reference, and local conditions before action.
- **Reject is the least conservative output.** It relies partly on canopy and
  terrain heuristics and should be compared with expert decisions before use.
- **Georeferencing assumes a north-up, untilted Web-Mercator view.** Supplying
  `--image-bounds` is more reliable than fitting bounds from overlay pixels.
- **OpenStreetMap coverage is incomplete.** It is not proof that an unmapped
  mountain trail does not exist.
- **The decision is advisory.** No Accept or Reject result should be used as
  an automatic field approval or safety determination.

## Testing

Run the unit tests:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Run a complete demo and inspect the generated evidence:

```bash
python scripts\make_demo_data.py
python -m trial_mapping.hm_route_poc ^
  --geojson data\demo_cases\A_valid_mapped\Map_Routes.geojson ^
  --visible data\demo_cases\A_valid_mapped\Map_01_Routes_Visible.png ^
  --hidden data\demo_cases\A_valid_mapped\Map_02_Routes_Hidden.png ^
  --reference file ^
  --reference-file data\demo_cases\A_valid_mapped\reference_trails.geojson ^
  --out runs\A_valid_mapped ^
  --no-satellite
```

## Project layout

- `trial_mapping/` contains the route-verification package.
- `scripts/` contains utilities such as the synthetic demo-data generator.
- `tests/` contains the unit tests.
- `data/sample_inputs/` contains example route, reference, and screenshot inputs.
- `data/demo_cases/` contains generated synthetic tickets.
- `runs/` contains analysis outputs.

## Proposed validation workflow

1. Run the pipeline on a representative set of historical tickets.
2. Populate expert fields in `review_log.csv`.
3. Measure Accept agreement, manual-review resolution, and Reject false positives.
4. Calibrate thresholds with `--config`.
5. Compare stronger imagery or segmentation techniques only after baseline
   performance is established.
