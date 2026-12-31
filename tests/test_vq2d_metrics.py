"""CPU-only regression tests for confidence ranking and AP ties."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ltvu.metrics import compute_average_precision_dict, get_metrics_vq2d


def evaluate(cases, *, reverse_ids=False):
    """Each case is (width, length, success, confidence)."""
    anns, preds = [], []
    for i, (width, length, success, score) in enumerate(cases):
        uid = f"{len(cases) - 1 - i if reverse_ids else i:03d}"
        boxes = [
            dict(fno=t, x1=0, y1=0, x2=width, y2=width)
            for t in range(length)
        ]
        predicted = boxes if success else [
            dict(box, fno=box["fno"] + 100) for box in boxes
        ]
        anns.append(dict(annotation_uid=uid, query_set="0", bboxes=boxes))
        preds.append(dict(annotation_uid=uid, query_sets={"0": {
            "bboxes": predicted, "score": score
        }}))
    result = {"results": {"videos": [
        {"video_uid": "v", "clips": [{"clip_uid": "c", "predictions": preds}]}
    ]}}
    with tempfile.TemporaryDirectory() as td:
        ap, pp = Path(td) / "ann.json", Path(td) / "pred.json"
        ap.write_text(json.dumps(anns))
        pp.write_text(json.dumps(result))
        return {k: v["metrics"] for k, v in get_metrics_vq2d(ap, pp).items()}


class TestAP(unittest.TestCase):
    def test_distinct_confidence_id_invariant(self):
        cases = [
            (width, i+1, success, score)
            for i, (width, success, score) in enumerate([
                (20, True, .91), (20, False, .31),
                (100, True, .92), (100, False, .32),
                (220, True, .93), (220, False, .33)
            ])
        ]
        first, renamed = evaluate(cases), evaluate(cases, reverse_ids=True)
        for bucket in ("all", "small", "medium", "large"):
            self.assertAlmostEqual(first[bucket]["taps"], .5)
            self.assertAlmostEqual(first[bucket]["staps"], .5)
            for metric, val in first[bucket].items():
                self.assertAlmostEqual(val, renamed[bucket][metric])
        # Recovery stays frame-micro averaged: 1+3+5 successful of 21 frames.
        self.assertAlmostEqual(first["all"]["rec"], 9 / 21)
        self.assertAlmostEqual(first["all"]["succ"], .5)
        self.assertAlmostEqual(first["all"]["r1_03"], .5)
        self.assertAlmostEqual(first["all"]["r1_05"], .5)

    def test_equal_confidences_are_one_operating_point(self):
        cases = [(w, i+1, i % 2 == 0, 1.0)
                 for i, w in enumerate((20, 20, 100, 100, 220, 220))]
        first, renamed = evaluate(cases), evaluate(cases, reverse_ids=True)
        for bucket in first:
            # At threshold 1.0 both precision and recall are 1/2.
            self.assertAlmostEqual(first[bucket]["taps"], .25)
            self.assertAlmostEqual(first[bucket]["staps"], .25)
            self.assertAlmostEqual(renamed[bucket]["taps"], .25)
            self.assertAlmostEqual(renamed[bucket]["staps"], .25)

    def test_mixed_ties_permutation_invariant(self):
        scores = np.array([.8, .8, .4, .4, .4])
        ious = np.array([1., 0., 1., 1., 0.])
        # Operating points (recall, precision) = (1/5, 1/2), (3/5, 3/5).
        # Precision envelope is 3/5 at each point; AP= (3/5)^2.
        for order in itertools.permutations(range(len(scores))):
            order = list(order)
            result = compute_average_precision_dict(
                ious[order], scores=scores[order]
            )
            self.assertAlmostEqual(result["mAP"], .36)
            np.testing.assert_allclose(result["precisions"][0], [.5, .6])
            np.testing.assert_allclose(result["recalls"][0], [.2, .6])

    def test_interpolated_precision_envelope_distinct_scores(self):
        # Two successful detections after one FP. Precision rises to 2/3
        # and recalls sum to 2/3, so VOC interpolated AP is 4/9.
        result = compute_average_precision_dict(
            np.array([1., 0., 1.]), scores=np.array([.5, .9, .7])
        )
        self.assertAlmostEqual(result["mAP"], 4 / 9)

    def test_same_length_tracks_and_empty_area_buckets(self):
        result = evaluate([(20, 1, True, 1.0), (20, 1, False, 1.0)])
        self.assertEqual(set(result), {"all", "small"})
        for metrics in result.values():
            self.assertAlmostEqual(metrics["taps"], .25)
            self.assertAlmostEqual(metrics["rec"], .5)
            self.assertAlmostEqual(metrics["succ"], .5)
        singleton = evaluate([(100, 1, True, .9)])
        self.assertEqual(set(singleton), {"all", "medium"})
        self.assertAlmostEqual(singleton["all"]["staps"], 1.)

    def test_bad_score_shape_or_nonfinite_is_not_silently_ranked(self):
        for scores in (np.array([1.]), np.array([1., np.nan]),
                       np.array([1., np.inf]), np.array([[1., 0.]])):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    compute_average_precision_dict(np.array([1., 0.]), scores=scores)

    def test_explicit_order_without_scores(self):
        result = compute_average_precision_dict(np.array([0., 1., 1.]))
        self.assertAlmostEqual(result["mAP"], 4 / 9)


if __name__ == "__main__":
    unittest.main()
