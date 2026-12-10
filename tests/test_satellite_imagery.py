import datetime as dt
import unittest
from types import SimpleNamespace

from trial_mapping.satellite_imagery import SatelliteImageryError, _date_range, _find_item
from shapely.geometry import box


class SatelliteImageryTests(unittest.TestCase):
    def test_date_range_rejects_start_after_end(self):
        with self.assertRaises(SatelliteImageryError):
            _date_range("2025-02-01", "2025-01-01")

    def test_scene_selection_prefers_latest_cloud_qualified_item(self):
        items = [
            SimpleNamespace(
                properties={"eo:cloud_cover": cloud},
                assets={name: object() for name in ("B04", "B03", "B02")},
                datetime=dt.datetime.fromisoformat(acquired),
                id=acquired,
            )
            for acquired, cloud in (
                ("2025-06-01T10:00:00+00:00", 3.0),
                ("2025-07-01T10:00:00+00:00", 45.0),
                ("2025-06-15T10:00:00+00:00", 10.0),
            )
        ]

        class Search:
            def items(self):
                return iter(items)

        class Client:
            def search(self, **kwargs):
                self.kwargs = kwargs
                return Search()

        client = Client()
        selected = _find_item(client, box(0, 0, 1, 1), "2025-01-01", "2025-12-31", 20.0)

        self.assertEqual(selected.id, "2025-06-15T10:00:00+00:00")
        self.assertEqual(client.kwargs["query"], {"eo:cloud_cover": {"lte": 20.0}})


if __name__ == "__main__":
    unittest.main()
