"""Unit tests for app.memory_store (SQLite WAL + FTS5 + secret denylist + soft-supersede)."""
from pathlib import Path
import tempfile
import threading
import unittest

from app.memory_store import MAX_EVENTS, MemoryStore, check_secret


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "mem.db"
        self.now = 1_700_000_000.0
        self.store = MemoryStore(self.db_path, clock=lambda: self.now)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_insert_reinforce_and_repr_hides_value(self):
        r1 = self.store.upsert(
            kind="profile_field",
            scope="section:profile",
            slot_key="profile.email",
            value="ada@example.test",
            source="explicit_user",
            confidence=0.90,
        )
        self.assertEqual(r1.action, "inserted")
        self.assertEqual(r1.item.sensitivity, "personal")
        self.assertEqual(r1.item.confirm_policy, "confirm_before_fill")
        self.assertNotIn("ada@example.test", repr(r1.item))

        # Raw personal value must NOT be indexed in FTS5.
        self.assertEqual(self.store.fts_search('"ada"'), [])
        hits = self.store.fts_search('"email"')
        self.assertEqual([h[0] for h in hits], [r1.item.id])

        # Same slot + same value -> reinforce in place.
        r2 = self.store.upsert(
            kind="profile_field",
            scope="section:profile",
            slot_key="profile.email",
            value="ADA@example.test",
            source="verified_form",
            confidence=0.80,
        )
        self.assertEqual(r2.action, "reinforced")
        self.assertEqual(r2.item.id, r1.item.id)
        self.assertEqual(r2.item.source, "explicit_user")
        self.assertGreater(r2.item.confidence, 0.90)

    def test_secret_denylist_and_untrusted_isolation(self):
        bad_cases = [
            ("profile.password", "hunter2"),
            ("auth.otp", "492817"),
            ("billing.cvv", "123"),
            ("profile.ssn", "123-45-6789"),
            ("billing.card_number", "4111 1111 1111 1111"),
            ("pref.note", "4111-1111-1111-1111"),
            ("pref.token", "sk-proj-1234567890abcdefghijklmnop"),
            ("pref.token", "ghp_1234567890abcdefghijklmnop"),
            ("pref.auth", "Bearer eyJhbGciOiJIUzI1NiJ9.abcdefghijklmno.pqrstuvwxyz"),
            ("pref.key", "-----BEGIN RSA PRIVATE KEY-----\nabc"),
            ("auth.2fa", "123456"),
            ("auth.pin", "9876"),
            ("payment.method", "visa"),
            ("profile.aadhaar", "1234 5678 9012"),
            ("profile.pan_card", "ABCDE1234F"),
            ("profile.passport", "P1234567"),
        ]
        for slot, val in bad_cases:
            res = self.store.upsert(
                kind="profile_field" if slot.startswith(("profile.", "billing.", "payment.")) else "preference",
                scope="global",
                slot_key=slot,
                value=val,
                source="explicit_user",
            )
            self.assertEqual(res.action, "rejected", f"Expected reject for {slot}={val}")
            self.assertTrue(res.reason.startswith("secret:"), res.reason)

        # Secret smuggled in summary must also be rejected.
        smuggled = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.note",
            value="harmless",
            summary="sk-proj-1234567890abcdefghijklmnop",
            source="explicit_user",
        )
        self.assertEqual(smuggled.action, "rejected")
        self.assertTrue(smuggled.reason.startswith("secret:"))

        # is_password=True always rejected.
        self.assertIsNotNone(check_secret("profile.city", "Pune", is_password=True))

        # Postal code (5-6 digits) is NOT treated as a credit card or secret pin.
        ok = self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.postal_code",
            value="411001",
            source="explicit_user",
        )
        self.assertEqual(ok.action, "inserted")

        # Untrusted sources cannot write anything; verified_cua cannot write user facts.
        r_ocr = self.store.upsert(
            kind="profile_field",
            scope="section:profile",
            slot_key="profile.city",
            value="Spoofed",
            source="ocr",
        )
        self.assertEqual(r_ocr.action, "rejected")
        r_cua = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Edge",
            source="verified_cua",
        )
        self.assertEqual(r_cua.action, "rejected")

    def test_bi_temporal_soft_supersede_and_authority(self):
        first = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Firefox",
            source="verified_form",
            confidence=0.80,
        )
        self.assertEqual(first.action, "inserted")

        # Higher authority supersedes atomically.
        second = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Brave",
            source="explicit_user",
            confidence=0.95,
        )
        self.assertEqual(second.action, "superseded")
        self.assertEqual(second.superseded_id, first.item.id)

        old_row = self.store.get(first.item.id)
        self.assertEqual(old_row.status, "superseded")
        self.assertEqual(old_row.superseded_by, second.item.id)
        self.assertEqual(self.store.get_active("preference", "global", "pref.browser").value, "Brave")

        # Lower authority cannot overwrite explicit_user.
        blocked = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Chrome",
            source="correction",
            confidence=0.85,
        )
        self.assertEqual(blocked.action, "conflict_ignored")
        self.assertEqual(self.store.get_active("preference", "global", "pref.browser").value, "Brave")

        # Supersedes link is recorded.
        links = self.store.get_links([second.item.id], relations=("supersedes",))
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0].src_id, second.item.id)
        self.assertEqual(links[0].dst_id, first.item.id)

    def test_forget_expire_export_and_bounded_events(self):
        a = self.store.upsert(
            kind="profile_field",
            scope="section:shipping",
            slot_key="shipping.city",
            value="Pune",
            source="explicit_user",
            expires_at=self.now + 10.0,
        )
        b = self.store.upsert(
            kind="preference",
            scope="global",
            slot_key="pref.browser",
            value="Brave",
            source="explicit_user",
        )
        self.store.add_link(a.item.id, b.item.id, "co_used")
        self.assertEqual(self.store.stats()["active"], 2)

        self.now += 20.0
        self.assertEqual(self.store.expire_stale(), 1)
        self.assertEqual(self.store.stats()["expired"], 1)

        self.assertEqual(self.store.forget("pref.browser"), 1)
        self.assertEqual(self.store.stats()["active"], 0)
        self.assertEqual(self.store.forget_all(hard_delete=True), 2)
        self.assertEqual(self.store.stats()["active"], 0)
        self.assertEqual(self.store.export()["items"], [])

        # Event log stays bounded to MAX_EVENTS.
        for i in range(MAX_EVENTS + 40):
            self.store.upsert(
                kind="preference",
                scope="global",
                slot_key=f"pref.k{i}",
                value=f"v{i}",
                source="explicit_user",
            )
        self.assertLessEqual(self.store.stats()["events"], MAX_EVENTS)

    def test_wal_concurrent_readers_and_writers(self):
        errors = []

        def writer(offset):
            try:
                for i in range(25):
                    self.store.upsert(
                        kind="app_quirk",
                        scope="app:chrome.exe",
                        slot_key=f"quirk.chrome.w{offset}_{i}",
                        value=f"hint {offset} {i}",
                        source="verified_cua",
                        confidence=0.7,
                    )
            except Exception as exc:
                errors.append(exc)

        def reader():
            try:
                other = MemoryStore(self.db_path)
                try:
                    for _ in range(30):
                        other.list_active(limit=50)
                        other.fts_search('"hint"')
                finally:
                    other.close()
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(1,)),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertEqual(self.store.stats()["active"], 50)
