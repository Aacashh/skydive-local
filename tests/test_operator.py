from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app.planner import plan, initial, compile_plan, action, inset_art, cloud
from app.session_store import load, save, forget, export
from training.dom_data import generate, relations


class OperatorTests(unittest.TestCase):
    def test_context_and_corrections(self):
        original = initial()
        route, steps = plan("Set shipping city to Pune then do the same for billing; actually Mumbai", original)
        self.assertEqual(route, "Local")
        self.assertEqual(original, initial())
        self.assertEqual(steps[-1]["after"]["Shipping city"], "Pune")
        self.assertEqual(steps[-1]["after"]["Billing city"], "Mumbai")
        for a, b in zip(steps, steps[1:]):
            self.assertEqual(a["after"], b["before"])
        _, follow = plan("set its PIN code to 02139 then copy billing pin to shipping",
                         steps[-1]["after"], steps[-1]["key"])
        self.assertEqual(follow[-1]["after"]["Shipping postal code"], "02139")
        self.assertRaises(ValueError, plan, "Do the same for billing", initial())

    def test_invalid_sibling_does_not_leave_partial_edits(self):
        state = initial()
        for text in ("Draw a house then submit", "Draw a house then move the roof right 800 pixels",
                     "Set shipping city to York and delete everything", "add task Test then open google"):
            self.assertRaises(ValueError, plan, text, state)
            self.assertEqual(state, initial())

    def test_geometry(self):
        _, steps = plan("Draw a house then make the roof blue and move the left window right", initial())
        after = steps[-1]["after"]["canvas"]
        self.assertEqual(after["roof"]["color"], "blue")
        self.assertEqual(after["left window"]["points"][0], [238, 227])
        self.assertEqual(after["right window"], steps[4]["after"]["canvas"]["right window"])
        for pts in ([[0,0],[300,300]], [[True,40],[20,20]], [[5,5]], [[50,50],[50,50]],
                    [[30,30],[640,500]], [[30,30],[400,300]]*41):
            self.assertRaises(ValueError, compile_plan, [action("stroke","demo","red",pts)], initial())
        edge = [action("stroke","line","blue",[[0,0],[640,400]])]
        inset_art(edge)
        self.assertEqual(edge[0]["points"], [[16,10],[624,390]])
        self.assertRaises(ValueError, inset_art, [action("stroke","bad","blue",[[0,0],[641,400]])])

    @patch("app.planner.cloud")
    def test_routing_and_validation(self, request):
        plan("draw a sun", initial(), route="auto")
        self.assertRaises(ValueError, plan, "external", initial())
        request.assert_not_called()
        request.return_value = [action("task",value="Verify tomorrow")]
        route, steps = plan("Could you schedule a reminder in my task list?", initial(), route="auto")
        self.assertEqual(route, "mistral-small-latest")
        self.assertEqual(steps[0]["after"]["Tasks"], "Verify tomorrow")
        for wrong in ([action("click", "submit")], [action("set","Billing city","York and submit")],
                      [dict(action("task",value="Review"), script="code")], [action("task",value="Review")]*13):
            request.return_value = wrong
            self.assertRaises(ValueError, plan, "Plan", initial(), route="cloud")

    @patch("app.planner.HTTPSConnection")
    def test_cloud_transport(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        data = dict(question="",actions=[action("stroke","boat","blue",[[50,40],[180,100]])])
        response.read.return_value = json.dumps(dict(choices=[
            dict(finish_reason="stop",message=dict(content=json.dumps(data)))])).encode()
        actions = cloud("Draw a boat", "test", None, initial(), [])
        self.assertEqual(actions, data["actions"])
        payload = json.loads(conn.return_value.request.call_args.args[2])
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertNotIn("Glasgow", str(payload))
        response.status = 429
        self.assertRaises(RuntimeError, cloud, "draw", "test", None, initial(), [])

    def test_persistence(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _, steps = plan("Draw a sun then set shipping city to York", initial())
            save(steps[-1]["after"], steps, folder)
            state, recent, enabled = load(folder)
            self.assertTrue(enabled)
            self.assertEqual(set(recent[-1]), {"key","title"})
            self.assertEqual(state, steps[-1]["after"])
            self.assertIn('id="sun"', export(state["canvas"],folder).read_text())
            bad = deepcopy(state)
            bad["canvas"]["sun"]["points"] = [[999,999],[111,111]]
            self.assertRaises(ValueError, save, bad, steps, folder)
            self.assertEqual(load(folder)[0],state)
            forget(folder)
            self.assertEqual(load(folder),(initial(),[],False))

    def test_dom_families_and_masked_memory(self):
        train, dev = generate("train",512), generate("dev",128)
        self.assertFalse({r["app"] for r in train} & {r["app"] for r in dev})
        self.assertEqual(sum(r["answer"]=="X" for r in dev),64)
        for r in dev:
            tags = relations(r["fields"],"none",r["command"]).splitlines()[2:]
            self.assertEqual(len(tags),4)
            self.assertTrue(all(t.split()[3:5] == ["0","0"] for t in tags))
