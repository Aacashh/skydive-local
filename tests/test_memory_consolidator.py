"""Unit tests for app.memory_consolidator and seams in conversation/session_store/live_forms."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from app import conversation, interface, live_forms, session_store
from app.memory_consolidator import MemoryConsolidator, parameterize_ril_action
from app.memory_retriever import MemoryRetriever
from app.memory_store import MemoryStore
from app.planner import initial


class MemoryConsolidatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "mem.db"
        self.now = 1_700_000_000.0
        self.store = MemoryStore(self.db_path, clock=lambda: self.now)
        self.retriever = MemoryRetriever(self.store, clock=lambda: self.now)
        self.consolidator = MemoryConsolidator(self.store, clock=lambda: self.now)

    def tearDown(self):
        self.consolidator.close()
        self.store.close()
        self.tmp.cleanup()

    def test_explicit_remember_and_forget(self):
        self.consolidator.handle_explicit_command("Remember my default browser is Brave")
        self.consolidator.handle_explicit_command("Remember my shipping city is new delhi")
        self.consolidator.handle_explicit_command("Remember my shipping postal code is 110-001")
        self.consolidator.handle_explicit_command("Remember my email is ada@example.test")
        self.consolidator.handle_explicit_command("Remember for chrome.exe: focus address bar with ctrl+l")
        self.assertTrue(self.consolidator.flush())

        self.assertEqual(self.store.get_active("preference", "global", "pref.browser").value, "Brave")
        self.assertEqual(self.store.get_active("profile_field", "section:shipping", "shipping.city").value, "New Delhi")
        self.assertEqual(self.store.get_active("profile_field", "section:shipping", "shipping.postal_code").value, "110001")
        self.assertEqual(self.store.get_active("profile_field", "section:profile", "profile.email").value, "ada@example.test")
        self.assertTrue(self.store.list_active(kind="app_quirk", scope="app:chrome.exe"))

        # Secret via explicit command must still be rejected.
        self.consolidator.handle_explicit_command("Remember my password is supersecretvalue")
        self.assertTrue(self.consolidator.flush())
        self.assertIsNone(self.store.get_active("preference", "global", "pref.password"))

        self.consolidator.handle_explicit_command("Forget my email")
        self.assertTrue(self.consolidator.flush())
        self.assertIsNone(self.store.get_active("profile_field", "section:profile", "profile.email"))

        self.consolidator.handle_explicit_command("Forget all memory")
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(self.store.stats()["active"], 0)

    def test_correction_overwrite_and_authority_protection(self):
        # Verified form fill (auth=2) can be overwritten by correction (auth=3).
        self.consolidator.record_form_fill("Shipping", {"City": "Lyon"})
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(
            self.store.get_active("profile_field", "section:shipping", "shipping.city").value,
            "Lyon",
        )
        self.consolidator.record_correction(old_value="Lyon", new_value="Paris")
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(
            self.store.get_active("profile_field", "section:shipping", "shipping.city").value,
            "Paris",
        )

        # Explicit user (auth=4) CANNOT be overwritten by correction (auth=3).
        self.consolidator.handle_explicit_command("Remember my shipping city is Pune")
        self.assertTrue(self.consolidator.flush())
        self.consolidator.record_correction(old_value="Pune", new_value="Mumbai")
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(
            self.store.get_active("profile_field", "section:shipping", "shipping.city").value,
            "Pune",
        )

    def test_verified_form_fill_creates_co_used_links(self):
        self.consolidator.record_form_fill("Shipping", {"City": "Pune", "Postal code": "411001"})
        self.assertTrue(self.consolidator.flush())
        city = self.store.get_active("profile_field", "section:shipping", "shipping.city")
        postal = self.store.get_active("profile_field", "section:shipping", "shipping.postal_code")
        self.assertIsNotNone(city)
        self.assertIsNotNone(postal)
        links = self.store.get_links([city.id], relations=("co_used",))
        neighbors = {lnk.dst_id if lnk.src_id == city.id else lnk.src_id for lnk in links}
        self.assertIn(postal.id, neighbors)

    def test_awm_recipe_parameterization_and_feedback(self):
        self.assertEqual(parameterize_ril_action('type!"lofi beats"'), 'type!"{query}"')
        self.assertEqual(parameterize_ril_action('open!"Brave"'), 'open!"{target}"')
        self.assertEqual(parameterize_ril_action('url!"https://example.com"'), 'url!"{url}"')

        pref = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Brave",
            source="explicit_user",
            confidence=0.80,
        ).item
        steps = [
            SimpleNamespace(action='click!"Search"', changed=True),
            SimpleNamespace(action='type!"lofi beats"', changed=True),
            SimpleNamespace(action='press!"Enter"', changed=True),
        ]
        self.consolidator.record_cua_outcome(
            goal="Search YouTube for lofi beats",
            status="done",
            app_exe="brave.exe",
            steps=steps,
            injected_item_ids=[pref.id],
        )
        self.assertTrue(self.consolidator.flush())

        # Recipe induced with placeholder instead of literal query.
        recipes = self.store.list_active(kind="workflow_recipe", scope="app:brave.exe")
        self.assertEqual(len(recipes), 1)
        data = json.loads(recipes[0].value)
        self.assertIn('type!"{query}"', data["steps"])
        self.assertNotIn("lofi beats", recipes[0].value)

        # Injected preference got reinforced.
        updated_pref = self.store.get(pref.id)
        self.assertEqual(updated_pref.success_count, 1)
        self.assertGreater(updated_pref.confidence, 0.80)

    def test_stuck_then_recovery_extracts_app_quirk(self):
        self.consolidator.record_cua_outcome(
            goal="focus address bar",
            status="stuck",
            app_exe="chrome.exe",
            steps=[SimpleNamespace(action='click!"Omnibox"', changed=False)],
        )
        self.assertTrue(self.consolidator.flush())

        self.now += 45.0
        self.consolidator.record_cua_outcome(
            goal="focus address bar",
            status="done",
            app_exe="chrome.exe",
            steps=[
                SimpleNamespace(action='hotkey!"ctrl+l"', changed=True),
                SimpleNamespace(action='type!"example.com"', changed=True),
            ],
        )
        self.assertTrue(self.consolidator.flush())

        quirks = self.store.list_active(kind="app_quirk", scope="app:chrome.exe")
        self.assertEqual(len(quirks), 1)
        self.assertIn("hotkey!", quirks[0].value)

        # Stuck older than 120 s should NOT link to recovery.
        self.consolidator.record_cua_outcome(
            goal="late",
            status="stuck",
            app_exe="notepad.exe",
            steps=['click!"Missing"'],
        )
        self.now += 130.0
        self.consolidator.record_cua_outcome(
            goal="late",
            status="done",
            app_exe="notepad.exe",
            steps=['hotkey!"ctrl+n"', 'type!"hi"'],
        )
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(self.store.list_active(kind="app_quirk", scope="app:notepad.exe"), [])

    def test_conversation_correction_metadata(self):
        sess = conversation.Session()
        d1 = sess.resolve("Start a list of ingredients starting with flour", conversation.Speech(1, (1, 1, 1, 1)), 2)
        sess.dispatched()
        d1.edit.attempted.set()
        sess.settle(True)
        d2 = sess.resolve("Actually, oat flour.", conversation.Speech(3, (1, 1, 1, 1)), 4)
        self.assertIsNotNone(d2.correction)
        self.assertEqual(d2.correction.old, "flour")
        self.assertEqual(d2.correction.new, "oat flour")
        self.assertEqual(d2.correction.label, "ingredients")

    def test_session_store_mirror_and_forget(self):
        folder = Path(self.tmp.name) / "ws"
        state = initial()
        state["Shipping city"] = "Pune"
        state["Shipping postal code"] = "411001"
        session_store.save(state, [], folder=folder, memory_store=self.store)
        city = self.store.get_active("profile_field", "section:shipping", "shipping.city")
        postal = self.store.get_active("profile_field", "section:shipping", "shipping.postal_code")
        self.assertIsNotNone(city)
        self.assertEqual(city.value, "Pune")
        self.assertIsNotNone(postal)
        self.assertEqual(len(self.store.get_links([city.id], relations=("co_used",))), 2)

        session_store.forget(folder=folder, memory_store=self.store)
        self.assertIsNone(self.store.get_active("profile_field", "section:shipping", "shipping.city"))

    def test_live_forms_from_memory_and_gate(self):
        self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.city",
            value="Pune",
            source="explicit_user",
        )

        class FakeField:
            IsPassword = IsOffscreen = False
            IsEnabled = True

            def __init__(self, i, name):
                self.uid = (i,)
                self.Name = name
                self.pattern = SimpleNamespace(IsReadOnly=False, Value="", SetValue=Mock(side_effect=self._w))

            def _w(self, value, waitTime):
                self.pattern.Value = value
                return True

            def GetRuntimeId(self):
                return self.uid

            def GetValuePattern(self):
                return self.pattern

        scan = {
            (1,): (interface.Control((1,), "group", "Shipping", (0, 0, 100, 100), parent=(0,)), None),
            (2,): (interface.Control((2,), "field", "", (0, 0, 60, 30), parent=(1,)), FakeField(2, "City")),
        }

        class FakeObs:
            def snapshot(self, hwnd=None):
                return SimpleNamespace(target_tag="tag-1")

        stop = Event()
        with patch.object(interface, "inspect", return_value=scan), \
             patch.object(live_forms, "foreground", return_value=7), \
             patch.object(live_forms, "WindowObserver", FakeObs):
            bindings = live_forms.plan("Fill city in Shipping from memory", "tag-1", 7, stop, retriever=self.retriever)
            self.assertEqual(len(bindings), 1)
            self.assertTrue(bindings[0].from_memory)
            self.assertEqual(bindings[0].value, "Pune")
            self.assertNotIn("Pune", repr(bindings))

            gate = live_forms.MemoryFillGate(bindings)
            approved = gate.consume(gate.token, "tag-1")
            with self.assertRaises(PermissionError):
                gate.consume(gate.token, "tag-1")  # Single-use!

            def verify(fn, _stop, _msg):
                self.assertTrue(fn())

            live_forms.apply(approved[0], 7, stop, verify, consolidator=self.consolidator)
            self.assertEqual(scan[(2,)][1].pattern.Value, "Pune")
            self.assertTrue(self.consolidator.flush())
            self.assertEqual(
                self.store.get_active("profile_field", "section:shipping", "shipping.city").success_count,
                1,
            )

            # Unconfirmed memory binding must be rejected by apply().
            with self.assertRaises(PermissionError):
                live_forms.apply(bindings[0], 7, stop, verify)

            # never_autofill item must be rejected by resolve_from_memory().
            self.store.upsert(
                kind="profile_field",
                scope="section:shipping",
                slot_key="shipping.city",
                value="SecretCity",
                confirm_policy="never_autofill",
                source="explicit_user",
            )
            with self.assertRaises(ValueError):
                live_forms.plan("Fill city in Shipping from memory", "tag-1", 7, stop, retriever=self.retriever)

    def test_real_cua_protocol_step_summary_and_receipt(self):
        from cua_protocol import AgentAction, StepReceipt, StepSummary

        # StepSummary path (with escaped quote inside type!"...").
        summaries = [
            StepSummary(step=1, ril='«click!"Search"»', status="changed"),
            StepSummary(step=2, ril='«type!"say \\"hi\\" now"»', status="changed"),
            StepSummary(step=3, ril='«click!"Ignore"»', status="unchanged"),
        ]
        self.consolidator.record_cua_outcome(
            goal='Search for say "hi" now',
            status="done",
            app_exe="brave.exe",
            steps=summaries,
        )
        # StepReceipt path (must ignore unchanged/failed and parameterize AgentAction).
        receipts = [
            StepReceipt(action=AgentAction(op="click", target_id=2), status="changed"),
            StepReceipt(action=AgentAction(op="type", text="private query"), status="changed"),
            StepReceipt(action=AgentAction(op="click", target_id=9), status="unchanged"),
        ]
        self.consolidator.record_cua_outcome(
            goal="Search private query",
            status="done",
            app_exe="chrome.exe",
            steps=receipts,
        )
        self.assertTrue(self.consolidator.flush())

        brave_recipes = self.store.list_active(kind="workflow_recipe", scope="app:brave.exe")
        self.assertEqual(len(brave_recipes), 1)
        self.assertIn("{query}", brave_recipes[0].value)
        self.assertNotIn("Ignore", brave_recipes[0].value)

        chrome_recipes = self.store.list_active(kind="workflow_recipe", scope="app:chrome.exe")
        self.assertEqual(len(chrome_recipes), 1)
        self.assertIn("{query}", chrome_recipes[0].value)
        self.assertNotIn("private query", chrome_recipes[0].value)
        self.assertNotIn("AgentAction(", chrome_recipes[0].value)
        self.assertNotIn("@9", chrome_recipes[0].value)

    def test_personal_correction_old_value_not_indexed_in_fts(self):
        self.consolidator.record_form_fill("Shipping", {"Email": "oldperson@example.test"})
        self.assertTrue(self.consolidator.flush())
        self.consolidator.record_correction(
            old_value="oldperson@example.test",
            new_value="newperson@example.test",
        )
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(self.store.fts_search('"oldperson"'), [])
        self.assertEqual(self.store.fts_search('"newperson"'), [])
        self.assertEqual(
            self.store.get_active("profile_field", "section:shipping", "shipping.email").value,
            "newperson@example.test",
        )

    def test_flush_after_close_returns_immediately(self):
        self.consolidator.close()
        self.assertTrue(self.consolidator.flush(timeout=0.5))
