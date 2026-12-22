from engine import *
import unittest


class Tests(unittest.TestCase):
    def test_window(self):
        h = History()
        self.assertEqual(h.extract(0, "a", 10, 0)[2:4], [0, 1])
        self.assertEqual(h.extract(5, "a", 30, 0)[1:4], [3, 1, 0])
        self.assertEqual(h.extract(605, "a", 30, 0)[2], 0)
        with self.assertRaises(ValueError):
            h.extract(1, "a", 2, 0)

    def test_isolation(self):
        h = History()
        h.extract(0, "a", 10, 0)
        self.assertEqual(h.extract(1, "b", 10, 0)[3], 1)

    def test_split(self):
        self.assertEqual(len(analyze(list(stream()))[-1]), 1200)
