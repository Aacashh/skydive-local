from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from app.cua_loop import CuaRunner
from app.desktop_operator import Panel, MODE_DESKFORGE, MODE_MISTRAL
from app.resume_context import Resume, requests_resume
from backends.deskforge import DeskForgePolicy
from backends.mistral_cua import MistralRealtimePolicy
from cua_protocol import AgentAction, AgentObservation, UiNode, StepReceipt


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.resume = Resume(("Ava Smith", "ava@example.org", "Skills: Python, C++"))
        self.field = UiNode(1, "field", "Email", (10, 20, 80, 100), ("focused",))
        self.obs = AgentObservation("turn", 1, 1, 3, "Fill this form using my résumé", "browser.exe",
                                    "Form", (123, 123), nodes=(self.field,), hwnd=11)

    def test_local_files(self):
        with tempfile.TemporaryDirectory() as d:
            text = Path(d) / "test.txt"
            text.write_text("Ava Smith\nPython\nPython")
            self.assertEqual(Resume.load(text).lines, ("Ava Smith", "Python"))
            docx = Path(d) / "test.docx"
            with ZipFile(docx, "w") as z:
                z.writestr("word/document.xml", '<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:t>Ava Smith</w:t></w:p>')
            self.assertEqual(Resume.load(docx).lines, ("Ava Smith",))

    def test_explicit_scoped_retrieval_both_backends(self):
        self.assertTrue(requests_resume(self.obs.goal))
        self.assertTrue(requests_resume("Answer using my CV"))
        self.assertFalse(requests_resume("resume playback"))
        self.assertFalse(requests_resume("Fill this form without using my resume"))
        self.assertFalse(requests_resume("Fill the application"))
        obs = replace(self.obs, resume_context=self.resume.context(self.obs))
        mistral = MistralRealtimePolicy(api_key="fake")
        self.assertIn("ava@example.org", mistral._build_messages(obs)[1]["content"])
        self.assertNotIn("ava@example.org", mistral._build_messages(self.obs)[1]["content"])
        policy = DeskForgePolicy.__new__(DeskForgePolicy)
        policy.prompt, policy.history = "", []
        req = policy.request(obs.goal, None, obs=obs)
        self.assertIn("ava@example.org", req["messages"][1]["content"][0]["text"])
        skills = replace(self.obs, nodes=(replace(self.field, name="Skills"),))
        self.assertIn("Python", self.resume.context(skills))
        self.assertNotIn("ava@example.org", self.resume.context(skills))

    def test_no_cloud_fallback_or_upload_without_permission(self):
        panel = Mock(_resume=self.resume, trace=None)
        panel._extract_target_identity.return_value = (11, "test.exe", "Form")
        params = dict(target=None, stop=threading.Event(), token=None, pointer=None, turn=None,
                      turn_id="turn", use_ui=False, use_som=False)
        result = Panel._run_cua_with_escalation(panel, self.obs.goal, mode=MODE_MISTRAL, **params)
        self.assertEqual(result.status, "ask")
        panel._ensure_cua_runner.assert_not_called()
        Panel._run_cua_with_escalation(panel, self.obs.goal, mode=MODE_DESKFORGE, **params)
        runner = panel._ensure_cua_runner.return_value
        self.assertIs(runner.run.call_args.kwargs["resume"], self.resume)
        panel._ensure_escalated_runner.assert_not_called()

    def test_reobserve_before_typing_and_never_submit_or_persist(self):
        perception, actuator, policy, memory = Mock(), Mock(last_delta=None), Mock(), Mock()
        perception.capture.return_value = self.obs
        perception.form_target_current.return_value = True
        actuator.execute.side_effect = lambda action, *a, **k: StepReceipt(action, "changed")
        submit = AgentAction("key", keys="enter")
        policy.decide.side_effect = [[AgentAction("type", text="ava@example.org"), submit], [submit]]
        runner = CuaRunner(perception, actuator, policy, memory_consolidator=memory, memory_retriever=memory)
        result = runner.run("Enter my email from my resume", resume=self.resume, resume_hwnd=11)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(policy.decide.call_count, 2)
        self.assertIsNone(policy.decide.call_args.kwargs["on_action"])
        self.assertEqual(actuator.execute.call_count, 1)
        self.assertFalse(memory.mock_calls)
        result = runner.run(self.obs.goal, resume=self.resume, resume_hwnd=22)
        self.assertEqual(result.status, "ask")
        self.assertEqual(policy.decide.call_count, 2)

    def test_sensitive_filled_and_unverified(self):
        action = AgentAction("type", text="ava@example.org")
        for field in (replace(self.field, value="taken"), replace(self.field, name="Password"),
                      replace(self.field, states=("focused", "document")), replace(self.field, states=())):
            self.assertTrue(self.resume.block_reason(action, replace(self.obs, nodes=(field,)), field))
        self.assertTrue(self.resume.block_reason(replace(action, text="fake@example.org"), self.obs, None))

    def test_page_reads_back_each_value_before_continuing(self):
        perception, actuator, policy = Mock(), Mock(last_delta=None), Mock()
        perception.form_target_current.return_value = True
        perception.capture.side_effect = [self.obs, self.obs]
        actuator.execute.side_effect = lambda action, *a, **kw: StepReceipt(action, "changed")
        result = CuaRunner(perception, actuator, policy).run(self.obs.goal, resume=self.resume, resume_hwnd=11)
        self.assertEqual(result.status, "ask")
        self.assertEqual(actuator.execute.call_count, 1)
        policy.decide.assert_not_called()

    def test_profile_sections(self):
        r = Resume(("Ava Smith", "ava@example.org | Denver, USA", "Education",
                    "State University B.Sc in Computing 2018 – 2022", "Work Experience",
                    "Northwind Software Engineer Jan 2023 – Apr 2025"))
        for label, expected in [("City", "Denver"), ("Graduation year", "2022"), ("Degree", "B.Sc"),
                                ("Most recent employer", "Northwind"), ("Job title", "Software Engineer")]:
            self.assertEqual(r.exact_value(label), expected)

    def test_context_draft_is_preview_only_and_requires_permission(self):
        from app.resume_context import attachment_task, configured_resume_path
        self.assertEqual(configured_resume_path(["--resume", "example.pdf"]), Path("example.pdf"))
        text = "Draft a cover letter using the attached PDF"
        self.assertTrue(attachment_task(text, self.resume))
        self.assertFalse(attachment_task("Write this without my PDF", self.resume))
        panel = Mock(_resume=self.resume)
        panel._extract_target_identity.return_value = (0, "", "")
        params = dict(mode=MODE_DESKFORGE, target=None, stop=threading.Event(), token=None, pointer=None,
                      turn=None, turn_id="t", use_ui=False, use_som=False)
        with patch("app.desktop_operator.generate_composed_text", return_value=("Draft", {"used_cloud":True})) as draft:
            self.assertEqual(Panel._run_cua_with_escalation(panel, text, **params).status, "ask")
            draft.assert_not_called()
            panel._resume = replace(self.resume, cloud=True)
            self.assertEqual(Panel._run_cua_with_escalation(panel, text, **params).status, "draft")
            self.assertIn("Python", draft.call_args.kwargs["resume_data"])
            self.assertNotIn("@", draft.call_args.kwargs["resume_data"])
            panel._ensure_cua_runner.assert_not_called()

    def test_drafting_model_never_silently_downgrades(self):
        from app.composition import generate_composed_text
        import json
        with patch("http.client.HTTPSConnection") as conn:
            resp = conn.return_value.getresponse.return_value
            resp.status, resp.read.return_value = 503, b""
            text, meta = generate_composed_text("Draft a letter", resume_data="Ava Smith", api_key="fake")
            self.assertFalse(meta["used_cloud"])
            self.assertFalse(text)
            conn.assert_called_once()
            req = conn.return_value.request.call_args
            self.assertEqual(json.loads(req.kwargs["body"])["model"], "mistral-large-4")
