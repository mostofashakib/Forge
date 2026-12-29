import unittest

import jmespath


class ReportedTest(unittest.TestCase):
    def test_a_filter_keeps_a_count_of_zero(self):
        data = {"rows": [{"id": "a", "count": 0}, {"id": "b"}, {"id": "c", "count": 4}]}
        self.assertEqual(jmespath.search("rows[?count].id", data), ["a", "c"])


if __name__ == "__main__":
    unittest.main()
