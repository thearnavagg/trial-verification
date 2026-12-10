import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import osmnx as ox
from shapely.geometry import box

from trial_mapping.hm_route_poc import Config, get_reference


class OSMTimeoutTests(unittest.TestCase):
    def test_configured_timeout_is_applied_to_osmnx(self):
        config = Config(osm_timeout_s=17)
        empty_result = gpd.GeoDataFrame(geometry=[], crs=4326)
        original_timeout = ox.settings.requests_timeout
        self.addCleanup(setattr, ox.settings, "requests_timeout", original_timeout)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("osmnx.features_from_bbox", return_value=empty_result) as request:
                _, status = get_reference(
                    "osm", box(0, 0, 1, 1), config, Path(temp_dir), None
                )

        self.assertEqual(status["status"], "ok")
        self.assertEqual(ox.settings.requests_timeout, 17)
        request.assert_called_once_with(bbox=(0, 0, 1, 1), tags={"highway": True})


if __name__ == "__main__":
    unittest.main()
