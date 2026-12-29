import unittest

from cachetools import FIFOCache


class ReportedTest(unittest.TestCase):
    def test_currsize_after_replacing_a_value(self):
        cache = FIFOCache(maxsize=8, getsizeof=lambda value: value)
        cache["a"] = 4
        cache["b"] = 3
        cache["a"] = 6
        self.assertEqual(cache["a"], 6)
        self.assertEqual(cache.currsize, sum(cache.values()))


if __name__ == "__main__":
    unittest.main()
