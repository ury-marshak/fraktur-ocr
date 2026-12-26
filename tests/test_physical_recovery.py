import unittest
from experiments.recovery.report import review, repair


class PhysicalReview(unittest.TestCase):
    def test_scores_only_queue_for_inspection(self):
        plan = dict(candidates=[dict(key="a"), dict(key=None)], pairs=[])
        review(plan, {"a":dict(probabilities={"print":.95})})
        self.assertEqual([c["inspect"] for c in plan["candidates"]], [True,False])
        self.assertNotIn("replace",plan["candidates"][0])

    def test_reject_stale_evidence(self):
        with self.assertRaises(ValueError):
            repair(dict(rows={},sha256="new"),{}, {}, dict(sha256="old"))
