import unittest

from cachetools import TTLCache


class Clock:
    now = 0

    def __call__(self):
        return self.now


class ReportedTest(unittest.TestCase):
    def test_an_expired_item_is_not_counted(self):
        clock = Clock()
        cache = TTLCache(maxsize=10, ttl=10, timer=clock)
        cache["a"] = 1
        cache["b"] = 2
        clock.now = 5
        cache["a"] = 3
        clock.now = 12
        self.assertNotIn("b", cache)
        self.assertEqual(len(cache), 1)


if __name__ == "__main__":
    unittest.main()
