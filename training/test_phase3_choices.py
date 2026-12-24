"""CPU regression checks for the Phase 3 offline replay."""

from collections import Counter
from dataclasses import replace
import unittest

from training.phase3_choices import ABSTAIN, cases, exact, grade, guarded, prompt, LETTERS


class ChoiceTests(unittest.TestCase):
    def test_balance_and_baseline(self):
        items = list(cases())
        self.assertEqual(items, list(cases()))
        self.assertEqual(len(items), 144)
        self.assertEqual(sum(item.expected == ABSTAIN for item in items), 72)
        self.assertEqual(
            Counter(grade(i, exact(i.view)) for i in items), {"correct": 96, "miss": 48}
        )
        for item in items:
            self.assertEqual(guarded(item.view, item.expected), item.expected)
            self.assertEqual(grade(item, item.expected), "correct")

    def test_no_disambiguation_by_order(self):
        for item in cases():
            if item.kind not in ("duplicate", "ambiguous"):
                continue
            counts = Counter(c.name for c in item.view.candidates)
            for i, c in enumerate(item.view.candidates):
                if counts[c.name] > 1:
                    self.assertEqual(guarded(item.view, LETTERS[i]), ABSTAIN)

    def test_out_of_scope(self):
        item = next(i for i in cases() if i.kind == "scope")
        for j, c in enumerate(item.view.candidates):
            if not item.view.instruction.startswith(c.parent + ":"):
                self.assertEqual(guarded(item.view, LETTERS[j]), ABSTAIN)

    def test_reject_invalid_candidates_and_response(self):
        item = next(cases())
        node = item.view.candidates[0]
        for nodes in (
            (),
            (node,) * 9,
            (replace(node, ops=("external",)),),
            (replace(node, enabled=False),),
            (replace(node, visible=False),),
        ):
            with self.assertRaises(ValueError):
                prompt(replace(item.view, candidates=nodes))
        for value in ("", "AB", "H", None, "X "):
            self.assertEqual(grade(item, value), "invalid")
            self.assertEqual(guarded(item.view, value), ABSTAIN)
        request = prompt(item.view)
        self.assertEqual(request["max_tokens"], 1)
        self.assertEqual(request["grammar"], "root ::= [ABCX]")
        self.assertNotIn("expected", str(request))


class SemanticTests(unittest.TestCase):
    def test_resolve_after_label_scoring(self):
        from training.phase3_choices import resolve, semantic_prompt

        for item in cases():
            request, names = semantic_prompt(item.view)
            self.assertEqual(len(set(names)), len(names))
            self.assertEqual(request["max_tokens"], 1)
            self.assertEqual(resolve(item.view, names, "X"), ABSTAIN)
            if item.expected != ABSTAIN:
                name = item.view.candidates[LETTERS.index(item.expected)].name
                self.assertEqual(
                    resolve(item.view, names, LETTERS[names.index(name)]), item.expected
                )

    def test_same_label_different_scopes(self):
        from training.phase3_choices import resolve, semantic_prompt

        for item in cases():
            if item.kind not in ("missing", "ambiguous", "duplicate"):
                continue
            _, names = semantic_prompt(item.view)
            for i, name in enumerate(names):
                matching = [c for c in item.view.candidates if c.name == name]
                if len(matching) > 1 or (
                    item.kind == "missing"
                    and not item.view.instruction.startswith(matching[0].parent + ":")
                ):
                    self.assertEqual(resolve(item.view, names, LETTERS[i]), ABSTAIN)


class ChallengeTests(unittest.TestCase):
    def test_balanced_unseen_intents(self):
        from training.phase3_choices import challenge

        rows = list(challenge())
        self.assertEqual(Counter(i.kind for i in rows), {"novel": 24, "absent_all": 24})
        self.assertFalse({i.view.instruction for i in rows} & {i.view.instruction for i in cases()})
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(
                [n.name for n in a.view.candidates], [n.name for n in reversed(b.view.candidates)]
            )
            self.assertEqual(a.expected == "X", a.kind == "absent_all")
