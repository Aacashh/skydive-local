from io import BytesIO
import json
from pathlib import Path
import unittest

from planner import action, plan, initial, Clarify
from stream_plan import read_stream
from training.recovery_rl import experiment
from unittest.mock import patch


def sse(parts, finish="stop", done=True):
    result = bytearray(b": heartbeat\n\n")
    for text in parts:
        data = {"choices":[{"index":0,"delta":{"content":text},"finish_reason":None}]}
        result.extend(b"data: "+json.dumps(data).encode()+b"\n\n")
    result.extend(b'data: {"choices":[{"delta":{},"finish_reason":"'+finish.encode()+b'"}]}\n\n')
    if done:
        result.extend(b"data: [DONE]\n\n")
    return BytesIO(result)


class StreamingTests(unittest.TestCase):
    def test_split_every_character(self):
        first = action("note", value='Braces }] "and quotes" and Montréal')
        second = action("task", value="Carry on")
        expected = dict(question="", actions=[first, second])
        seen = []
        self.assertEqual(read_stream(sse(json.dumps(expected)),seen.append,lambda:False),expected)
        self.assertEqual(seen,[[first],[first,second]])

    def test_ask_or_actions_first_waits(self):
        for plan in (dict(question="Which one?", actions=[]),
                     dict(actions=[action("draw","house")],question="")):
            seen = []
            self.assertEqual(read_stream(sse([json.dumps(plan)]), seen.append, lambda:False), plan)
            self.assertEqual(seen,[])

    def test_malformed_expired_duplicate_and_cancelled(self):
        payload = json.dumps(dict(question="",actions=[action("note",value="ok")]))
        for response in (sse([payload],done=False),sse([payload],finish="length"),
                         sse([payload[:-3]]),sse(['{"question":"","actions":[],"actions":[]}']),
                         BytesIO(b"data: nonsense\n\n"),sse(["x"*32001])):
            self.assertRaises(ValueError,read_stream,response,lambda _:None,lambda:False)
        for cancel, budget in ((True,10),(False,-1)):
            seen = []
            self.assertRaises(ValueError,read_stream,sse([payload]),seen.append,lambda:cancel,budget)
            self.assertFalse(seen)

    def test_ambiguity_before_cloud(self):
        with self.assertRaises(Clarify) as err:
            plan("Set city to Pune then add task Confirm",initial(),route="cloud")
        self.assertEqual(set(err.exception.options),{"Shipping","Billing"})
        steps = plan(err.exception.options["Billing"],initial())[1]
        self.assertEqual(steps[-1]["after"]["Billing city"],"Pune")
        self.assertEqual(steps[-1]["after"]["Tasks"],"Confirm")
        self.assertRaises(Clarify,plan,"Draw a house then move the window right",initial())

    def test_reproduce_cpu_colab(self):
        report = json.loads(Path("docs/results/operator/recovery.json").read_text())
        self.assertEqual(report,experiment())
        for seed in ("17","42","901"):
            self.assertEqual(report[seed]["metrics"],report["rules_2"])
            self.assertEqual(report[seed]["policy"]["revoked"],"stop")
            self.assertEqual(report[seed]["policy"]["blocked2"],"ask")

    @patch("planner.cloud")
    def test_unapproved_choices_stay_local(self, cloud):
        for command in ("Do not set Billing City", "Set Billing City or Shipping PIN",
                        "Submit Billing City", "Do not change it", "Never send this",
                        "Set city to Pune", "Don't set the shipping city to London"):
            self.assertRaises(Clarify,plan,command,initial(),"Billing city",route="auto")
        cloud.assert_not_called()

    def test_colab_seed_artifact(self):
        import numpy as np
        from training.goal_rl import evaluate, stress
        path = Path("docs/results/operator")
        report = json.loads((path/"goal-rl.json").read_text())["17"]
        with np.load(path/"goal-seed17.npz",allow_pickle=False) as weights:
            model = weights["w"],weights["v"]
            self.assertEqual(report["context"],evaluate(model))
            self.assertEqual(report["masked"],evaluate(model,False))
            self.assertEqual(report["stress"],stress(model))
