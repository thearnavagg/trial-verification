"""Retrieve, cache, and visualize Sentinel-2 imagery for a candidate route."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math
import os
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pystac_client.exceptions import APIError
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import box
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("hm_poc.satellite")

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
BANDS = ("B04", "B03", "B02")
RESOLUTION_M = 10
CACHE_TTL = dt.timedelta(hours=24)


class SatelliteImageryError(RuntimeError):
    """A user-actionable failure retrieving or processing satellite imagery."""


def _cache_root() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    return Path(root if root else Path.home() / ".cache") / "hm_route_poc" / "sentinel2"


def _date_range(start_date: str | None, end_date: str | None) -> tuple[str, str]:
    today = dt.date.today()
    start = dt.date.fromisoformat(start_date) if start_date else today - dt.timedelta(days=730)
    end = dt.date.fromisoformat(end_date) if end_date else today
    if start > end:
        raise SatelliteImageryError("Satellite start date must be on or before end date.")
    return start.isoformat(), end.isoformat()


def _make_cache_key(route, margin_m: float, start: str, end: str, max_cloud: float,
                    tile_size_km: float) -> str:
    payload = b"|".join((
        route.wkb,
        f"{margin_m:.3f}|{start}|{end}|{max_cloud:.2f}|{tile_size_km:.2f}|{RESOLUTION_M}".encode(),
    ))
    return hashlib.sha256(payload).hexdigest()


def _output_grid(route, margin_m: float):
    route_series = gpd.GeoSeries([route], crs="EPSG:4326")
    metric_crs = route_series.estimate_utm_crs()
    if metric_crs is None:
        raise SatelliteImageryError("Could not determine a projected CRS for the route.")
    route_metric = route_series.to_crs(metric_crs).iloc[0]
    aoi = route_metric.buffer(margin_m).envelope
    left, bottom, right, top = aoi.bounds
    left = math.floor(left / RESOLUTION_M) * RESOLUTION_M
    top = math.ceil(top / RESOLUTION_M) * RESOLUTION_M
    width = max(1, math.ceil((right - left) / RESOLUTION_M))
    height = max(1, math.ceil((top - bottom) / RESOLUTION_M))
    return metric_crs, aoi, (left, bottom, right, top), width, height, from_origin(
        left, top, RESOLUTION_M, RESOLUTION_M
    )


def _find_item(client, tile_geometry, start: str, end: str, max_cloud: float):
    search = client.search(
        collections=[COLLECTION],
        intersects=tile_geometry.__geo_interface__,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lte": max_cloud}},
        limit=100,
    )
    suitable = []
    for item in search.items():
        cloud = item.properties.get("eo:cloud_cover")
        if cloud is None or float(cloud) > max_cloud or any(name not in item.assets for name in BANDS):
            continue
        acquired = item.datetime
        if acquired is None:
            continue
        suitable.append((acquired, float(cloud), item))
    if not suitable:
        return None
    return max(suitable, key=lambda row: (row[0], -row[1]))[2]


def _open_band(url: str):
    return rasterio.open(url)


def _write_window(dataset, item, window: Window, transform, crs):
    signed_item = planetary_computer.sign(item)
    destination_transform = window_transform(window, transform)
    out = np.zeros((len(BANDS), int(window.height), int(window.width)), dtype=np.uint16)
    for band_index, band_name in enumerate(BANDS):
        try:
            with _open_band(signed_item.assets[band_name].href) as source:
                reproject(
                    source=rasterio.band(source, 1),
                    destination=out[band_index],
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=source.nodata,
                    dst_transform=destination_transform,
                    dst_crs=crs,
                    dst_nodata=0,
                    resampling=Resampling.bilinear,
                )
        except RasterioError as exc:
            raise SatelliteImageryError(
                f"Could not read Sentinel-2 asset {band_name} for item {item.id}: {exc}"
            ) from exc
    dataset.write(out, window=window)
    return bool(np.any(out))


def _stretch_rgb(data: np.ndarray, nodata: int = 0) -> np.ndarray:
    rgb = np.moveaxis(data.astype(np.float32), 0, -1)
    valid = np.any(data != nodata, axis=0)
    display = np.zeros_like(rgb, dtype=np.uint8)
    if not valid.any():
        return display
    for index in range(3):
        values = rgb[..., index][valid]
        low, high = np.percentile(values, (2, 98))
        if high <= low:
            high = low + 1
        stretched = np.clip((rgb[..., index] - low) / (high - low), 0, 1)
        display[..., index] = np.where(valid, stretched * 255, 0).astype(np.uint8)
    return display


def _render(tif_path: Path, image_path: Path, overlay_path: Path, route, reference_gdf):
    with rasterio.open(tif_path) as src:
        scale = min(1.0, 1800 / max(src.width, src.height))
        out_shape = (3, max(1, round(src.height * scale)), max(1, round(src.width * scale)))
        data = src.read((1, 2, 3), out_shape=out_shape, resampling=Resampling.bilinear)
        rgb = _stretch_rgb(data, src.nodata or 0)
        bounds = src.bounds
        crs = src.crs

    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb, extent=extent, origin="upper")
    ax.set_title("Sentinel-2 true-color RGB")
    ax.set_xlabel(f"Easting ({crs})")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(image_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(rgb, extent=extent, origin="upper")
    if reference_gdf is not None and len(reference_gdf):
        refs = reference_gdf
        if refs.crs is None:
            raise SatelliteImageryError("Reference data has no CRS; cannot overlay it on satellite imagery.")
        refs = refs.to_crs(crs).clip(box(bounds.left, bounds.bottom, bounds.right, bounds.top))
        if len(refs):
            refs.plot(ax=ax, color="#f0d44a", linewidth=1.0, alpha=0.85, linestyle="--",
                      label="Mapped reference lines")
    gpd.GeoSeries([route], crs="EPSG:4326").to_crs(crs).plot(
        ax=ax, color="#e53935", linewidth=2.2, label="Candidate route"
    )
    ax.set_title("Sentinel-2 imagery with candidate route and mapped references")
    ax.set_xlabel(f"Easting ({crs})")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(overlay_path, dpi=160)
    plt.close(fig)


def retrieve_satellite_imagery(
    route,
    out_dir: Path,
    reference_gdf=None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_cloud: float = 20.0,
    margin_m: float = 1000.0,
    tile_size_km: float = 20.0,
) -> dict:
    """Create a cached RGB GeoTIFF and PNG views for a route."""
    if not 0 <= max_cloud <= 100:
        raise SatelliteImageryError("Maximum cloud coverage must be between 0 and 100.")
    if margin_m < 0 or tile_size_km <= 0:
        raise SatelliteImageryError("Imagery margin must be non-negative and tile size must be positive.")
    start, end = _date_range(start_date, end_date)
    metric_crs, aoi, bounds, width, height, transform = _output_grid(route, margin_m)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_tif = out_dir / "satellite_rgb.tif"
    output_meta = out_dir / "satellite_metadata.json"
    cache_dir = _cache_root() / _make_cache_key(route, margin_m, start, end, max_cloud, tile_size_km)
    cached_tif, cached_meta = cache_dir / output_tif.name, cache_dir / output_meta.name

    if cached_tif.exists() and cached_meta.exists():
        try:
            cached = json.loads(cached_meta.read_text(encoding="utf-8"))
            checked = dt.datetime.fromisoformat(cached["cache_created_at"])
            if dt.datetime.now(dt.timezone.utc) - checked < CACHE_TTL:
                shutil.copy2(cached_tif, output_tif)
                cached["cache_hit"] = True
                output_meta.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                _render(output_tif, out_dir / "satellite_rgb.png", out_dir / "satellite_overlay.png",
                        route, reference_gdf)
                return cached
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            log.warning("Ignoring invalid or expired Sentinel-2 cache entry at %s", cache_dir)

    try:
        client = pystac_client.Client.open(STAC_URL, timeout=30)
    except (APIError, OSError, requests.exceptions.RequestException) as exc:
        raise SatelliteImageryError(f"Could not connect to the Planetary Computer STAC API: {exc}") from exc
    tile_pixels = max(1, round(tile_size_km * 1000 / RESOLUTION_M))
    acquisitions, missing_tiles = [], []
    any_valid_data = False
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 3,
        "dtype": "uint16",
        "crs": metric_crs,
        "transform": transform,
        "nodata": 0,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }

    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(output_tif, "w", **profile) as dst:
                dst.update_tags(
                    source="Microsoft Planetary Computer Sentinel-2 L2A",
                    bands="B04 red, B03 green, B02 blue",
                    resolution_m=RESOLUTION_M,
                    reflectance_scale=0.0001,
                )
                for row_start in range(0, height, tile_pixels):
                    for col_start in range(0, width, tile_pixels):
                        tile_window = Window(
                            col_start, row_start,
                            min(tile_pixels, width - col_start),
                            min(tile_pixels, height - row_start),
                        )
                        tile_transform = window_transform(tile_window, transform)
                        tile_bounds = rasterio.transform.array_bounds(
                            int(tile_window.height), int(tile_window.width), tile_transform
                        )
                        tile_poly_metric = box(*tile_bounds)
                        if not tile_poly_metric.intersects(aoi):
                            continue
                        tile_poly_ll = gpd.GeoSeries([tile_poly_metric], crs=metric_crs).to_crs(4326).iloc[0]
                        try:
                            item = _find_item(client, tile_poly_ll, start, end, max_cloud)
                        except (APIError, OSError, requests.exceptions.RequestException) as exc:
                            raise SatelliteImageryError(
                                f"Sentinel-2 STAC search failed for tile {tile_bounds}: {exc}"
                            ) from exc
                        if item is None:
                            missing_tiles.append([round(v, 1) for v in tile_bounds])
                            continue
                        try:
                            tile_has_data = _write_window(dst, item, tile_window, transform, metric_crs)
                        except SatelliteImageryError:
                            raise
                        if tile_has_data:
                            any_valid_data = True
                        acquisitions.append({
                            "item_id": item.id,
                            "datetime": item.datetime.isoformat() if item.datetime else None,
                            "cloud_cover_percent": float(item.properties["eo:cloud_cover"]),
                            "tile_bounds_projected": [round(v, 1) for v in tile_bounds],
                        })
    except SatelliteImageryError:
        output_tif.unlink(missing_ok=True)
        raise
    except RasterioError as exc:
        output_tif.unlink(missing_ok=True)
        raise SatelliteImageryError(f"Could not create the satellite GeoTIFF: {exc}") from exc

    if not any_valid_data:
        output_tif.unlink(missing_ok=True)
        raise SatelliteImageryError(
            f"No Sentinel-2 L2A imagery met the cloud/date criteria for the route AOI "
            f"({start} to {end}, cloud <= {max_cloud:.1f}%)."
        )

    metadata = {
        "status": "partial" if missing_tiles else "ok",
        "source": "Microsoft Planetary Computer, Sentinel-2 L2A",
        "stac_api": STAC_URL,
        "collection": COLLECTION,
        "search": {
            "start_date": start,
            "end_date": end,
            "max_cloud_cover_percent": max_cloud,
            "surrounding_margin_m": margin_m,
            "tile_size_km": tile_size_km,
        },
        "acquisitions": acquisitions,
        "missing_tiles_projected": missing_tiles,
        "crs": metric_crs.to_string(),
        "bounds_projected": [round(v, 3) for v in bounds],
        "width_pixels": width,
        "height_pixels": height,
        "resolution_m": RESOLUTION_M,
        "bands": [{"asset": name, "color": color, "scale": 0.0001}
                  for name, color in zip(BANDS, ("red", "green", "blue"))],
        "nodata": 0,
        "cache_created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cache_hit": False,
    }
    with rasterio.open(output_tif, "r+") as dst:
        dst.update_tags(
            acquisition_dates=", ".join(sorted({
                a["datetime"][:10] for a in acquisitions if a["datetime"]
            })),
            item_ids=", ".join(sorted({a["item_id"] for a in acquisitions})),
        )
    output_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _render(output_tif, out_dir / "satellite_rgb.png", out_dir / "satellite_overlay.png",
            route, reference_gdf)

    cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output_tif, cached_tif)
    shutil.copy2(output_meta, cached_meta)
    return metadata
