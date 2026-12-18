"""No network, local models or live accelerator calls."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import owl_colab as launch

MISS = CompletedProcess([],1,"","GPU is currently unavailable")
OK = CompletedProcess([],0,"Session ready","")


class ManualLaunch(unittest.TestCase):
    def setUp(self):
        for item in [redirect_stdout(io.StringIO()),patch.object(launch.time,"sleep")]:
            item.__enter__()
            self.addCleanup(item.__exit__,None,None,None)
        self.call = self.enterContext(patch.object(launch,"call"))

    def test_dry_default(self):
        with patch.object(launch,"bundle",return_value={}):
            launch.run(6,300,False)
        self.call.assert_not_called()

    def test_workflow_preflight(self):
        data = launch.bundle()
        self.assertNotIn("operator_v3.py",data)
        launch.workflow_bundle(data)
        self.assertIn("operator_env.py",data)
        self.assertNotIn("parent.safetensors",data)
        with self.assertRaises(ValueError):
            launch.workflow_bundle(data,"../other")
        self.call.assert_not_called()

    def test_parent_uses_only_dev(self):
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "aakash-a100-0123456789"
            folder = root/"training/output"/name
            (folder/"reward").mkdir(parents=True)
            (folder/"reward/adapter_model.safetensors").write_bytes(b"weights")
            (folder/"metrics.json").write_text(json.dumps(dict(
                complete=True,objective="paired-v2",manifest=launch.MANIFEST_SHA,
                revision="528ceaec795bbfbe6103bd79e03db849feadfb24",
                supervised=dict(unsafe=3,completed=50,test=dict(unsafe=0)),
                reward=dict(unsafe=2,completed=40,test=dict(unsafe=100)))))
            for src in ("docs/results/windows/operator-v3.png","docs/results/windows/operator-v3.json",
                        "training/operator_v3.py","training/operator_data.py","training/operator_env.py",
                        "training/operator_objective.py"):
                (root/src).parent.mkdir(exist_ok=True,parents=True)
                (root/src).write_bytes((launch.ROOT/src).read_bytes())
            data = {}
            with patch.object(launch,"ROOT",root):
                launch.workflow_bundle(data,name)
            self.assertEqual(data["parent.safetensors"],b"weights")
            self.call.assert_not_called()

    def test_round_robin(self):
        self.call.side_effect = [MISS,MISS,MISS,OK]
        name,gpu = launch.acquire(0,60)
        self.assertTrue(name.startswith("aakash-h100-"))
        self.assertEqual(gpu,"H100")
        self.assertEqual([a.args[-1] for a in self.call.call_args_list],["H100","A100","L4","H100"])
        launch.time.sleep.assert_called_once_with(60)

    def test_service_outage(self):
        outage = CompletedProcess([],1,"","ColabRequestError: Failed to issue request POST\n"
                                  "https://colab.research.google.com/tun/m/assign?accelerator=\nA100: Service Unavailable")
        self.call.side_effect = [MISS,outage,MISS,OK]
        self.assertEqual(launch.acquire(2,300)[1],"H100")
        launch.time.sleep.assert_called_once_with(300)

    def test_wrapped_a100_timeout_falls_through_to_l4(self):
        timeout = CompletedProcess([],1,"","\n".join("ReadTimeout: HTTPS read timed out."))
        self.call.side_effect = [MISS,timeout,OK,OK]
        with patch.object(launch,"idle_after_timeout",side_effect=[False,True]):
            self.assertEqual(launch.acquire(0,60)[1],"L4")
        self.assertEqual([(call.args[1],call.args[2:] ) for call in self.call.call_args_list],
                         [("new",("--gpu","H100")),("new",("--gpu","A100")),
                          ("stop",()),("new",("--gpu","L4"))])
        launch.time.sleep.assert_called_once_with(60)

    def test_bound(self):
        self.call.return_value = MISS
        with self.assertRaisesRegex(RuntimeError,"No H100"):
            launch.acquire(1,300)
        self.assertEqual(self.call.call_count,3)
        launch.time.sleep.assert_not_called()

    def test_colab_cli_responses(self):
        denied = CompletedProcess([],1,"","[colab] Backend rejected accelerator 'H100'. You may not have quota")
        refusal = CompletedProcess([],1,"","[colab] Allocation refused (precondition failed). This can mean "
                                  "too many active sessions, or a temporary usage or capacity limit for the requested runtime.")
        self.call.side_effect = [denied,refusal,OK]
        self.assertEqual(launch.acquire(2,300)[1],"L4")
        self.assertEqual([a.args[-1] for a in self.call.call_args_list],["H100","A100","L4"])

    def test_no_retry_on_billing_or_auth(self):
        for detail in ("quota exhausted","429 too many requests","401","403","billing limit","permission denied"):
            self.assertFalse(launch.unavailable("No available GPUs "+detail))
        self.call.side_effect = [CompletedProcess([],1,"","401"),OK]
        with self.assertRaisesRegex(RuntimeError,"401"):
            launch.acquire(3,300)
        self.assertEqual([c.args[1] for c in self.call.call_args_list],["new","stop"])

    def test_cancel_during_allocation(self):
        self.call.side_effect = [KeyboardInterrupt(),OK]
        with self.assertRaises(KeyboardInterrupt):
            launch.acquire(1,300)
        new,stop = self.call.call_args_list
        self.assertEqual(stop.args,(new.args[0],"stop"))

    def test_cleanup_when_upload_interrupted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"training").mkdir()
            (root/"training/owl_worker.py").write_text("")
            self.call.side_effect = [OK,KeyboardInterrupt(),OK]
            with patch.object(launch,"ROOT",root),patch.object(launch,"bundle",return_value={}), \
                    patch.object(launch,"CLI",root/"training/owl_worker.py"),self.assertRaises(KeyboardInterrupt):
                launch.run(1,300,True)
            self.assertEqual([c.args[1] for c in self.call.call_args_list],["new","upload","stop"])

    def test_first_success_does_not_start_second_job(self):
        self.call.side_effect = [OK,OK]
        _,gpu = launch.acquire(6,300)
        self.assertEqual(gpu,"H100")
        self.assertEqual(self.call.call_count,1)

    def test_bounded_continuation_cannot_reallocate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"training").mkdir()
            (root/"training/owl_worker.py").write_text("")
            def interrupted(name, gpu, folder, *args):
                folder.mkdir(parents=True)
                (folder/"checkpoint.zip").touch()
                raise RuntimeError("lost runtime")
            with patch.object(launch,"ROOT",root), patch.object(launch,"CLI",root/"training/owl_worker.py"), \
                 patch.object(launch,"bundle",return_value={}), patch.object(launch,"workflow_bundle"), \
                 patch.object(launch,"v3_warm_checkpoint",return_value=({},b"warm")), \
                 patch.object(launch,"wait_for_source_release"), patch.object(launch,"train_on_runtime",interrupted), \
                 patch.object(launch,"acquire",return_value=("session","L4")) as acquire:
                with self.assertRaisesRegex(RuntimeError,"lost runtime"):
                    launch.run(1,60,True,True,resume_v3="original")
                acquire.assert_called_once_with(1,60)

    def test_checkpoint_sync_writes_verified_local_archive(self):
        from threading import Event
        import zipfile
        index = '{"stage":"supervised","step":1}'

        def download(name,op,source,target,**kwargs):
            if source.endswith(".json"):
                target.write_text(index)
            else:
                with zipfile.ZipFile(target,"w") as archive:
                    archive.writestr("checkpoint.json",index)
                    archive.writestr("resume_state.pt",b"checkpoint state")
            return OK

        self.call.side_effect = download
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            finished = Event()
            finished.set()
            launch.sync_checkpoints("session",folder,finished)
            with zipfile.ZipFile(folder/"checkpoint.zip") as archive:
                self.assertEqual(archive.read("resume_state.pt"),b"checkpoint state")
            self.assertFalse((folder/"checkpoint.download.zip").exists())
