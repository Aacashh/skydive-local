from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import numpy as np

from app.draft import Draft
from app.mistral_voice import configured_key, SpeechError, transcribe


class VoiceTests(unittest.TestCase):
    def test_phrasing(self):
        for command, expected in (
            ("Could you please change my shipping city to New Delhi?", "New Delhi"),
            ("Please, set the billing PIN code to 110,001.", "110001"),
            ("My shipping zip code is 0 2 1 3 9.", "02139"),
            ("Set billing city to São Paulo, please.", "São Paulo"),
            ("Fill in the shipping postal code with 75001.", "75001"),
            ("Shipping city should be Salt Lake City.", "Salt Lake City"),
        ):
            with self.subTest(command=command):
                self.assertEqual(Draft().preview(command).value, expected)
        for text in ("Set shipping city to York or Bath", "Set my billing city to New Delhi and submit",
                     "Set shipping pin code to 100", "Please set the city to Paris",
                     "Set shipping city to York, no, Bristol.", "Set billing city to London then submit"):
            self.assertRaises(ValueError, Draft().preview, text)

    @patch.dict("os.environ", {"MISTRAL_KEY": "", "MISTRAL_API_KEY": ""})
    def test_key_sources(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "app"
            root.mkdir()
            (root.parent / ".env").write_text('MISTRAL_KEY="parent"')
            self.assertEqual(configured_key(root), "parent")
            (root / ".env").write_text("MISTRAL_API_KEY=project")
            self.assertEqual(configured_key(root), "project")
            with patch.dict("os.environ", {"MISTRAL_API_KEY": "env"}):
                self.assertEqual(configured_key(root), "env")

    @patch("app.mistral_voice.HTTPSConnection")
    def test_connector(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"text":" London. "}'
        cancel = Event()
        signal = np.ones(500)
        self.assertEqual(transcribe(signal, "test", cancel), "London.")
        self.assertEqual(connection.call_args.args, ("api.mistral.ai",))
        self.assertIn(b"RIFF", client.request.call_args.kwargs["body"])
        self.assertEqual(client.request.call_args.kwargs["headers"]["Authorization"], "Bearer test")
        for status in (302, 401, 403, 429, 500):
            response.status = status
            self.assertRaises(SpeechError, transcribe, signal, "test", cancel)
        response.status = 200
        response.read.return_value = b'{}'
        self.assertRaises(SpeechError, transcribe, signal, "test", cancel)
        client.request.reset_mock()
        self.assertRaises(SpeechError, transcribe, np.zeros(500), "test", cancel)
        cancel.set()
        self.assertEqual(transcribe(signal, "test", cancel), "")
        client.request.assert_not_called()
