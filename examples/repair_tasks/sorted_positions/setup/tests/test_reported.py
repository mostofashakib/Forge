import unittest

from sortedcontainers import SortedList


class ReportedTest(unittest.TestCase):
    def test_positions_after_a_removal(self):
        numbers = SortedList(range(3000))
        self.assertEqual(numbers[1500], 1500)
        del numbers[10]
        self.assertEqual(numbers[1500], 1501)


if __name__ == "__main__":
    unittest.main()
