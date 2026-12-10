import json
import tempfile
import unittest
from pathlib import Path

from trial_mapping.hm_route_poc import parse_coordinates, write_coordinate_geojson


class CoordinateInputTests(unittest.TestCase):
    def test_parse_semicolon_separated_longitude_latitude_pairs(self):
        coordinates = parse_coordinates("15.1,47.2; 15.3,47.4")

        self.assertEqual(coordinates, [[15.1, 47.2], [15.3, 47.4]])

    def test_parse_rejects_out_of_range_coordinates(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            parse_coordinates("181,47; 15,48")

    def test_parse_requires_two_distinct_points(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            parse_coordinates("15,47; 15,47")

    def test_write_geojson_creates_candidate_route_feature(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "route.geojson"
            write_coordinate_geojson([[15.1, 47.2], [15.3, 47.4]], path)
            route = json.loads(path.read_text(encoding="utf-8"))

        feature = route["features"][0]
        self.assertEqual(feature["geometry"]["type"], "LineString")
        self.assertEqual(feature["geometry"]["coordinates"], [[15.1, 47.2], [15.3, 47.4]])
        self.assertEqual(feature["properties"]["role"], "candidate")


if __name__ == "__main__":
    unittest.main()
