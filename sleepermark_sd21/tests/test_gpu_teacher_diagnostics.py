"""CPU-only regression tests for GPU diagnostic helpers and W&B history."""
import json
import math
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnostic_logs
import gpu_teacher_diagnostics as diag
from wandb_offline import history


def varint(n):
    result = bytearray()
    while n >= 128:
        result.append((n & 127) | 128)
        n >>= 7
    result.append(n)
    return bytes(result)


def field(n, value):
    return varint(n * 8 + 2) + varint(len(value)) + value


def write_fixture(path, records):
    with path.open("wb") as f:
        f.write(struct.pack("<4sHB", b":W&B", 0xBEE1, 0))
        for record in records:
            remaining_data = record
            first = True
            while remaining_data:
                room = 32768 - f.tell() % 32768
                if room < 7:
                    f.write(bytes(room))
                    continue
                chunk, remaining_data = remaining_data[:room-7], remaining_data[room-7:]
                kind = (1 if first else 4) if not remaining_data else (2 if first else 3)
                crc = zlib.crc32(bytes([kind]) + chunk) & 0xffffffff
                f.write(struct.pack("<IHB", crc, len(chunk), kind) + chunk)
                first = False


def history_item(key, value):
    return field(1, key.encode()) + field(16, json.dumps(value).encode())


class DiagnosticTests(unittest.TestCase):
    def test_weights_and_projection_optimum(self):
        for t in diag.TIMESTEPS:
            w, p, optimum = diag.loss_weights(t)
            self.assertAlmostEqual(optimum, w / (w + p))
        self.assertGreater(diag.loss_weights(10)[2], diag.loss_weights(500)[2])
        self.assertAlmostEqual(diag.loss_weights(250)[2], 0.02 / 1.02)

    def test_x0_prediction_types(self):
        import torch
        alpha = torch.tensor(0.3)
        x0, eps = torch.randn(1, 4, 3, 3), torch.randn(1, 4, 3, 3)
        a, b = alpha.sqrt(), (1-alpha).sqrt()
        xt = a*x0 + b*eps
        for kind, pred in (("epsilon", eps), ("v_prediction", a*eps-b*x0)):
            recovered, recovered_eps = diag.x0_and_epsilon(pred, xt, alpha, kind)
            torch.testing.assert_close(recovered, x0)
            torch.testing.assert_close(recovered_eps, eps)

    def test_fragmented_history_and_global_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "stage2"
            root.mkdir()
            path = root / "offline.wandb"
            items = [history_item("Validation/accuracy", 0.75),
                     history_item("Validation/global_step", 15000),
                     history_item("media", "x" * 70000)]
            record = field(2, b"".join(field(1, item) for item in items) + field(2, bytes([8, 2])))
            write_fixture(path, [record])
            rows = list(history(path))
            self.assertEqual(rows[0]["_step"], 2)
            self.assertEqual(rows[0]["Validation/global_step"], 15000)
            out = Path(tmp) / "out"
            out.mkdir()
            report = diagnostic_logs.collect([root], out)
            value = report["metrics"]["stage2:Validation/accuracy"]
            self.assertEqual(value["last_step"], 15000)
            self.assertEqual(value["step_source"], "training_global_step")
            self.assertFalse(report["read_errors"])

    def test_checkpoint_flow_on_cpu_with_mock_pipeline(self):
        import types
        from unittest.mock import patch
        import torch
        from PIL import Image

        class Vae:
            config = types.SimpleNamespace(scaling_factor=1.0)
            def decode(self, z):
                return types.SimpleNamespace(sample=torch.zeros(len(z), 3, 512, 512))
            def encode(self, x):
                z = torch.zeros(len(x), 4, 64, 64)
                return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mean=z, std=z))

        class Pipe:
            vae = Vae()
            scheduler = types.SimpleNamespace(config={})
            image_processor = types.SimpleNamespace(
                postprocess=lambda x, **kw: [Image.new("RGB", (512, 512)) for _ in x])
            def set_progress_bar_config(self, **kw):
                pass
            def __call__(self, prompts, **kw):
                return types.SimpleNamespace(images=torch.zeros(len(prompts), 4, 64, 64))

        class Decoder:
            def __call__(self, z):
                return -torch.ones(len(z), 48)

        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.DDIMScheduler = types.SimpleNamespace(from_config=lambda config: object())
        fake_diffusers.UNet2DConditionModel = object
        generator = torch.Generator
        def cpu_generator(device):
            return generator(device="cpu")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, {"diffusers": fake_diffusers}), \
             patch.object(diag, "STEPS", ()), \
             patch.object(diag.P, "read_json", return_value={"test": [{"text": str(i)} for i in range(10)]}), \
             patch.object(torch, "Generator", side_effect=cpu_generator):
            report = {"status": "running", "errors": {}}
            result = diag.checkpoint_eval(Pipe(), Decoder(), torch.zeros(48, dtype=torch.bool),
                                          Path(tmp), report, 2)
            self.assertEqual(result["results"]["clean_sd21/plain"]["png8"]["mean_ba"], 1.0)
            self.assertEqual(result["results"]["clean_sd21/triggered"]["latent"]["n"], 10)
            self.assertTrue((Path(tmp) / "report.md").is_file())

    def test_summary(self):
        result = diag.summary([24, 33, 41])
        self.assertAlmostEqual(result["mean_ba"], (24+33+41)/144)
        self.assertEqual(result["detection_at_33"], 2/3)
        self.assertEqual(result["detection_at_41"], 1/3)
        self.assertIsNone(diag.summary([])["mean_ba"])


if __name__ == "__main__":
    unittest.main()
