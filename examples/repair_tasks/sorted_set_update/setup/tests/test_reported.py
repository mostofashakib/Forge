import unittest

from sortedcontainers import SortedSet


class ReportedTest(unittest.TestCase):
    def test_update_with_a_value_already_held(self):
        numbers = SortedSet(range(100))
        numbers.update([5, 200])
        self.assertEqual(list(numbers), [*range(100), 200])


if __name__ == "__main__":
    unittest.main()
