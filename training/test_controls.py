"""Offline checks only. Do not allocate hardware, download weights or run inference."""
import json
import unittest
from unittest.mock import patch

from training import owl_colab, owl_recipe


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(owl_colab,"call",side_effect=AssertionError("No Colab calls")):
            cls.data = owl_colab.bundle()

    def test_upload_boundary(self):
        self.assertEqual(set(self.data),owl_recipe.FILES|set(owl_colab.FILES)|{
            "manifest.json","digest.txt","owl_windows.py","windows_vision.py","owl_recipe.py"})
        self.assertEqual(len(json.loads(self.data["sources.json"])),240)
        self.assertEqual(sum(len(p["items"]) for p in json.loads(self.data["panels.json"]).values()),45)

    def test_integrity(self):
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            owl_recipe.validate(dict(self.data,**{"train.json":b"[]"}),owl_colab.MANIFEST_SHA)
        with self.assertRaisesRegex(ValueError,"manifest"):
            owl_recipe.validate(self.data,"0"*64)

    def test_splits_and_composition(self):
        rows = json.loads(self.data["controls.json"])
        self.assertEqual(len({r["fp"] for r in rows}),len(rows))
        for split in ("train","dev","test"):
            pairs = json.loads(self.data[split+".json"])
            self.assertEqual(len(pairs),owl_recipe.COUNTS[split])
            self.assertEqual({p[4] for p in pairs},{"present","late","duplicate","missing"})
            self.assertEqual(len({(rows[i]["name"],*a,*b) for i,a,b,*_ in pairs}),len(pairs))
            self.assertGreater(sum(p[5] for p in pairs),len(pairs)*.65)
            self.assertEqual({rows[p[0]]["source"] for p in pairs},{"fluent","ground"})

    def test_schedules(self):
        for gpu,cap in (("H100",79),("A100",39),("A100",79)):
            sizes = owl_recipe.profile(gpu,cap)
            self.assertEqual(max(sizes),128 if cap==79 else 64)
            for n in sizes:
                self.assertEqual(owl_recipe.UPDATE_PAIRS%n,0)
        self.assertEqual(owl_recipe.profile("NVIDIA L4",22),[32,16,8,4])
        self.assertEqual(owl_recipe.profile("Tesla T4",14),[16,8,4])
        for gpu,cap in (("T4",12),("L4",16),("H100",20)):
            with self.assertRaises(ValueError):
                owl_recipe.profile(gpu,cap)
        self.assertEqual(owl_recipe.WARM_PAIRS%owl_recipe.UPDATE_PAIRS,0)
        self.assertEqual(owl_recipe.COUNTS["train"]%owl_recipe.UPDATE_PAIRS,0)
