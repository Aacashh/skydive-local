"""Unit tests for app.memory_retriever (hybrid recall, decay, privacy, latency)."""
from pathlib import Path
import tempfile
import unittest

from app.memory_retriever import DEFAULT_TOKEN_BUDGET, MemoryRetriever
from app.memory_store import MemoryStore


class MemoryRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "mem.db"
        self.now = 1_700_000_000.0
        self.store = MemoryStore(self.db_path, clock=lambda: self.now)
        self.retriever = MemoryRetriever(self.store, clock=lambda: self.now)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_bm25_and_fuzzy_asr_typo_recall(self):
        self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Brave",
            summary="default_browser=Brave",
            tags="brave browser web default",
            source="explicit_user",
            confidence=0.95,
        )
        self.store.upsert(
            kind="workflow_recipe",
            scope="app:whatsapp.exe",
            slot_key="recipe.whatsapp.open_chat",
            value='{"steps":["click Search","type {contact}"]}',
            summary="whatsapp.exe open chat -> click Search, type {contact}",
            tags="whatsapp chat conversation message",
            source="verified_cua",
            confidence=0.75,
        )
        self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.city",
            value="New Delhi",
            tags="shipping city new delhi address",
            source="explicit_user",
            confidence=0.95,
        )

        # ASR typo: "brew" -> "brave"
        r1 = self.retriever.retrieve("open brew browser")
        self.assertTrue(any(s.item.slot_key == "pref.browser" for s in r1.items))

        # ASR typo: "chart" -> "chat"
        r2 = self.retriever.retrieve("open chart", app_exe="whatsapp.exe")
        self.assertTrue(any(s.item.slot_key == "recipe.whatsapp.open_chat" for s in r2.items))

        # ASR typo: "new dully" -> "new delhi"
        r3 = self.retriever.retrieve("fill shipping city new dully")
        self.assertTrue(any(s.item.slot_key == "shipping.city" for s in r3.items))

    def test_scope_boost_and_co_used_link_expansion(self):
        city = self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.city",
            value="Pune",
            tags="shipping city",
            source="verified_form",
            confidence=0.85,
        ).item
        postal = self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.postal_code",
            value="411001",
            tags="shipping postal code",
            source="verified_form",
            confidence=0.85,
        ).item
        self.store.add_link(city.id, postal.id, "co_used")
        self.store.add_link(postal.id, city.id, "co_used")

        res = self.retriever.retrieve("fill city in Shipping", ui_labels=("City",))
        keys = [s.item.slot_key for s in res.items]
        self.assertIn("shipping.city", keys)
        self.assertIn("shipping.postal_code", keys)
        self.assertIn("[field:confirm]", res.formatted)

    def test_kind_specific_recency_decay_and_reject_auto_retract(self):
        old_pref = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.theme_old",
            value="light",
            tags="theme color ui",
            source="explicit_user",
            confidence=0.90,
        ).item
        # Advance clock 120 days -> old item decays strongly relative to fresh item.
        self.now += 120 * 86400.0
        fresh_pref = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.theme_new",
            value="dark",
            tags="theme color ui",
            source="explicit_user",
            confidence=0.90,
        ).item
        res = self.retriever.retrieve("theme color")
        self.assertEqual(res.items[0].item.id, fresh_pref.id)
        self.assertGreater(res.items[0].recency_freq, res.items[1].recency_freq)

        # Reject twice -> penalty applies; reject 3rd time -> auto-retracted.
        self.assertEqual(self.store.record_feedback([fresh_pref.id], outcome="reject"), [])
        r_penalized = self.retriever.retrieve("theme color")
        pen = next(s for s in r_penalized.items if s.item.id == fresh_pref.id)
        self.assertLess(pen.reject_penalty, 1.0)

        self.store.record_feedback([fresh_pref.id], outcome="reject")
        retracted = self.store.record_feedback([fresh_pref.id], outcome="reject")
        self.assertEqual(retracted, [fresh_pref.id])
        r_after = self.retriever.retrieve("theme color")
        self.assertNotIn(fresh_pref.id, r_after.item_ids)
        self.assertEqual(self.store.get(fresh_pref.id).status, "retracted")
        self.assertEqual(self.store.get(old_pref.id).status, "active")

    def test_cloud_privacy_redaction_and_token_budget(self):
        self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.city",
            value="Pune",
            tags="shipping city",
            source="explicit_user",
        )
        self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Brave",
            tags="shipping browser",
            source="explicit_user",
        )

        cloud_res = self.retriever.retrieve("shipping browser city", allow_personal=False)
        self.assertNotIn("Pune", cloud_res.formatted)
        self.assertIn("shipping.city=<local_saved>", cloud_res.formatted)
        self.assertIn("Brave", cloud_res.formatted)
        self.assertGreaterEqual(cloud_res.redacted_count, 1)

        local_res = self.retriever.retrieve("shipping browser city", allow_personal=True)
        self.assertIn("Pune", local_res.formatted)
        self.assertEqual(local_res.redacted_count, 0)

        # Token budget hard cap (<= token_budget * 4 chars).
        for i in range(10):
            self.store.upsert(
                kind="app_quirk",
                scope="app:chrome.exe",
                slot_key=f"quirk.chrome.q{i}",
                value=f"very helpful chrome recovery quirk number {i} with extra words for budget test",
                summary=f"very helpful chrome recovery quirk number {i} with extra words for budget test",
                tags="chrome quirk recovery",
                source="verified_cua",
            )
        capped = self.retriever.retrieve("chrome quirk recovery", app_exe="chrome.exe",
                                         max_items=10, token_budget=DEFAULT_TOKEN_BUDGET)
        self.assertLessEqual(len(capped.formatted), DEFAULT_TOKEN_BUDGET * 4)

    def test_optional_embedder_rrf_fusion(self):
        class StubEmbedder:
            def embed(self, text):
                low = text.casefold()
                return (1.0 if "music" in low or "spotify" in low else 0.0, 0.1)

        self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.player",
            value="Spotify",
            summary="pref.player=Spotify",
            tags="audio",
            source="explicit_user",
        )
        retriever = MemoryRetriever(self.store, embedder=StubEmbedder(), clock=lambda: self.now)
        res = retriever.retrieve("play music")
        self.assertTrue(any(s.item.slot_key == "pref.player" for s in res.items))

    def test_500_item_p95_latency_under_10ms(self):
        for i in range(500):
            kind = "app_quirk" if i % 2 == 0 else "workflow_recipe"
            app = f"app{i % 10}.exe"
            self.store.upsert(
                kind=kind,
                scope=f"app:{app}",
                slot_key=f"{'quirk' if i % 2 == 0 else 'recipe'}.app{i % 10}.item_{i}",
                value=f"step sequence {i} for {app} action",
                summary=f"{app} action {i} -> click target, type {{query}}",
                tags=f"{app} search open click item{i}",
                source="verified_cua",
                confidence=0.75,
            )

        latencies = []
        queries = [
            ("search video", "app1.exe"),
            ("open chat", "app2.exe"),
            ("click item5", "app5.exe"),
            ("brew browser", "app0.exe"),
            ("action 42", "app3.exe"),
        ]
        # Warm cache once, then measure 40 retrievals.
        self.retriever.retrieve("warm up", app_exe="app0.exe")
        for n in range(40):
            goal, exe = queries[n % len(queries)]
            res = self.retriever.retrieve(goal, app_exe=exe)
            latencies.append(res.latency_ms)

        latencies.sort()
        p95 = latencies[int(0.95 * len(latencies)) - 1]
        self.assertLess(p95, 10.0, f"p95 latency too high: {p95:.2f} ms (max={max(latencies):.2f} ms)")

    def test_no_cross_section_bleed_and_never_autofill_excluded(self):
        self.store.upsert(
            kind="profile_field",
            scope="section:billing",
            slot_key="billing.city",
            value="BillingCity",
            source="explicit_user",
        )
        self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.email",
            value="blocked@example.test",
            confirm_policy="never_autofill",
            source="explicit_user",
        )
        # Shipping must NEVER receive billing.city, and never_autofill must be excluded.
        found = self.retriever.lookup_profile_fields(("city", "email"), section="Shipping")
        self.assertNotIn("city", found)
        self.assertNotIn("email", found)

        # Billing itself still resolves its own city.
        billing_found = self.retriever.lookup_profile_fields(("city",), section="Billing")
        self.assertEqual(billing_found["city"].value, "BillingCity")

    def test_cached_item_expires_without_intervening_write(self):
        self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.temp",
            value="Temporary",
            tags="temporary cache expire",
            source="explicit_user",
            expires_at=self.now + 30.0,
        )
        first = self.retriever.retrieve("temporary cache expire")
        self.assertTrue(any(s.item.slot_key == "pref.temp" for s in first.items))

        # Advance clock past expiry with NO intervening store write.
        self.now += 60.0
        second = self.retriever.retrieve("temporary cache expire")
        self.assertFalse(any(s.item.slot_key == "pref.temp" for s in second.items))
