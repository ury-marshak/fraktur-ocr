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


class BudgetTests(unittest.TestCase):
    def test_physical_neighbor_required(self):
        from experiments.recovery.budget import rescue
        row = dict(text="Vorlagen für das Schnittmuster")
        flag = dict(prose=False, letters=25, similarity=.82, gp=.30, printed=.3)
        self.assertFalse(rescue(row,flag,[]))
        self.assertTrue(rescue(row,flag,[17]))
        self.assertFalse(flag["prose"])

    def test_bound_and_zero(self):
        from experiments.recovery.budget import shortlist
        pair = (dict(text="Zusam⸗"),dict(text="menhang"))
        self.assertEqual(shortlist([pair]*20, 0), [])
        self.assertEqual(shortlist([pair]*20, 2), [0,1])
        with self.assertRaises(ValueError):shortlist([pair], -1)

    def test_trim_does_not_use_neighboring_baseline(self):
        from experiments.recovery.trim import clip_right
        box=[10,50,510,80]
        other=[[10,80,400,110],[10,51,30,82]]
        self.assertEqual(clip_right(box,other),510)
        self.assertEqual(clip_right(box,other+[[11,51,410,80]]),413)
