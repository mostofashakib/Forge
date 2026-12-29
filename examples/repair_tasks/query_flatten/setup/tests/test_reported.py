import unittest

import jmespath


class ReportedTest(unittest.TestCase):
    def test_tags_come_back_as_one_list(self):
        data = {"people": [{"tags": ["a", "b"]}, {"tags": ["c"]}]}
        self.assertEqual(jmespath.search("people[*].tags[]", data), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
