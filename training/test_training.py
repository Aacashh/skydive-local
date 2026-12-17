"""Fast tests. No Torch, model weights, GPU, network or Colab runtime required."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

from form_policy import TARGETS
from training import colab_pilot, launch_training
from training.dataset import SPLITS, build, digest, synthetic


class TrainingTests(unittest.TestCase):
    def test_family_split_and_target(self):
        families = set()
        for split in SPLITS:
            rows = [row for _, row in synthetic(split, 20, 17)]
            self.assertEqual(sum(r["answer"] == "ASK" for r in rows), 4)
            current = {r["family"] for r in rows}
            self.assertFalse(current & families)
            families |= current
            for row in rows:
                if row["answer"] in TARGETS:
                    name = row["rows"][TARGETS.index(row["answer"])][0]
                    self.assertIn(name, row["instruction"])

    def test_build(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            build(path, count=20)
            data = json.loads((path / "manifest.json").read_text())
            seen = set()
            for split in SPLITS:
                index = path / f"{split}.jsonl"
                self.assertEqual(data["splits"][split]["sha256"], digest(index))
                for line in index.read_text().splitlines():
                    row = json.loads(line)
                    self.assertEqual(digest(path / row["image"]), row["image_sha256"])
                    self.assertNotIn(row["image_sha256"], seen)
                    seen.add(row["image_sha256"])

    @patch("training.colab_pilot.subprocess.run")
    def test_read_only_default(self, run):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            colab_pilot.execute("colab", folder)
            run.assert_called_once_with(["colab", "--auth=oauth2", "sessions"], check=True, timeout=120)
            with zipfile.ZipFile(folder / "training.zip") as archive:
                self.assertEqual(tuple(archive.namelist()), colab_pilot.FILES)

    @patch("training.colab_pilot.subprocess.run")
    @patch("training.colab_pilot.time.sleep")
    def test_ambiguous_allocation(self, sleep, run):
        run.side_effect = [None, subprocess.TimeoutExpired("new", 300),
                           subprocess.CalledProcessError(1, "stop"), None]
        with TemporaryDirectory() as temp, self.assertRaises(subprocess.TimeoutExpired):
            colab_pilot.execute("colab", Path(temp), "L4")
        commands = [item.args[0] for item in run.call_args_list]
        self.assertEqual([cmd[2] for cmd in commands], ["sessions", "new", "stop", "stop"])
        self.assertEqual(commands[2][-1], commands[1][4])
        self.assertEqual(commands[3][-1], commands[1][4])
        sleep.assert_called_once_with(5)

    @patch("training.colab_pilot.subprocess.run")
    def test_stop_after_failed_upload(self, run):
        run.side_effect = [None, None, TimeoutError(), None]
        with TemporaryDirectory() as temp, self.assertRaises(TimeoutError):
            colab_pilot.execute("colab", Path(temp), "A100")
        commands = [item.args[0] for item in run.call_args_list]
        self.assertEqual([cmd[2] for cmd in commands], ["sessions", "new", "upload", "stop"])
        self.assertEqual(commands[-1][-1], commands[1][4])

    @patch("training.launch_training.subprocess.run")
    def test_remote_unpack_and_pilot_arguments(self, run):
        with TemporaryDirectory() as temp:
            content = Path(temp)
            colab_pilot.pack(content / "training.zip")
            root = content / "skydive"
            def pretend(cmd, **kwargs):
                self.assertEqual(kwargs["cwd"], root)
                if "training.dataset" in cmd:
                    generated = root / "training/generated"
                    generated.mkdir()
                    (generated / "manifest.json").write_text("{}")
                if "training.train" in cmd:
                    self.assertEqual(cmd[cmd.index("--steps") + 1], "20")
                    out = root / cmd[cmd.index("--output") + 1]
                    out.mkdir(parents=True)
                    (out / "run.json").write_text("{}")
                return Mock(returncode=0)
            run.side_effect = pretend
            launch_training.launch(content)
            with zipfile.ZipFile(content / "results.zip") as archive:
                self.assertIn("sft/run.json", archive.namelist())
                self.assertIn("manifest.json", archive.namelist())

    @patch("training.colab_pilot.subprocess.run")
    def test_incomplete_download_and_partial_training(self, run):
        for missing in [True, False]:
            def simulate(cmd, **_):
                if cmd[2] == "download":
                    with zipfile.ZipFile(cmd[-1], "w") as archive:
                        if not missing:
                            info = {"stage": "sft", "smoke": False, "status": "partial"}
                            archive.writestr("sft/run.json", json.dumps(info))
                            archive.writestr("sft/adapter_model.safetensors", b"mock")
                            archive.writestr("sft/adapter_config.json", "{}")
            run.side_effect = simulate
            with TemporaryDirectory() as temp, self.assertRaises(RuntimeError):
                colab_pilot.execute("colab", Path(temp), "A100")
            self.assertEqual(run.call_args.args[0][2], "stop")
