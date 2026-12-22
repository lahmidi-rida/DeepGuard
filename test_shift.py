import json
import unittest
from pathlib import Path
import numpy as np
from shift import START, WIDTH, scenario, score, evaluate


class DriftTests(unittest.TestCase):
    def test_pairing(self):
        stable, y = scenario(7, False)
        shifted, labels = scenario(7, True)
        np.testing.assert_array_equal(y, labels)
        np.testing.assert_array_equal(stable[:START], shifted[:START])
        np.testing.assert_array_equal(stable[:, [0,1,2,4]], shifted[:, [0,1,2,4]])
        self.assertTrue(np.any(stable[START:,5] != shifted[START:,5]))

    def test_delayed_labels_are_unavailable(self):
        x, y = scenario(4, True)
        stop = START-1000
        baseline = score(x, y, START, stop)
        y[stop:] = 1-y[stop:]
        np.testing.assert_allclose(score(x, y, START, stop), baseline)
        with self.assertRaises(ValueError):
            score(x, y, START, START+1)

    def test_queue_size_and_order(self):
        records = evaluate(1, True)
        self.assertEqual(len(records), 72)
        for row in records:
            self.assertEqual(row["reviewed"], WIDTH*row["budget"]//100)
            self.assertLessEqual(row["caught"], min(row["reviewed"], row["fraud"]))
        for i in range(0,len(records),3):
            counts = [row["caught"] for row in records[i:i+3]]
            self.assertEqual(counts, sorted(counts))

    def test_saved_experiment(self):
        rows = json.loads(Path(__file__).with_name("shift.json").read_text())
        self.assertEqual(len(rows), 12*2*6*4*3)
        paired = {}
        for row in rows:
            if row["method"] == "amount":
                key = row["seed"], row["start"], row["budget"]
                result = row["caught"], row["fraud"]
                self.assertEqual(paired.setdefault(key, result), result)
        self.assertEqual(len(paired), 12*6*3)
