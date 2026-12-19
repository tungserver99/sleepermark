"""CPU tests for pilot scheduling and checkpoint selection."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pilot_training as pilot


class PilotTests(unittest.TestCase):
    def test_sampler_matches_torch_and_resume(self):
        import torch
        from torch.utils.data import DataLoader
        data = list(range(23))
        torch.manual_seed(123)
        original = iter(DataLoader(data, batch_size=5, shuffle=True))
        expected = [x.tolist() for x in original]
        torch.manual_seed(123)
        sampler = pilot.EpochBatches(len(data), 5, 123)
        loader = DataLoader(data, batch_sampler=sampler)
        it = iter(loader)
        first = [next(it).tolist(), next(it).tolist()]
        state = torch.get_rng_state()
        shuffle_seed = sampler.shuffle_seed
        remaining = [x.tolist() for x in it]
        self.assertEqual(first + remaining, expected)
        torch.set_rng_state(state)
        resumed = pilot.EpochBatches(len(data), 5, 123)
        resumed.configure(0, 2, shuffle_seed)
        restored = DataLoader(data, batch_sampler=resumed, generator=torch.Generator().manual_seed(0))
        self.assertEqual([x.tolist() for x in restored], remaining)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_adapter_preserves_horizon_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)):
            path = pilot.make_adapter()
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
            self.assertIn('num_training_steps=args.max_train_steps', source)
            self.assertIn('global_step >= pilot_stop_step', source)
            self.assertIn('accelerator.load_state(args.resume_from_checkpoint)', source)
            self.assertIn('shuffle_seed', source)
            self.assertNotIn("save_pretrained(os.path.join(args.output_dir, 'unet')", source)

    def test_selects_only_complete_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (500, 1000):
                (root / f"checkpoint-{step}").mkdir()
            ckpt = root / "checkpoint-500"
            (ckpt / "unet").mkdir()
            for file in ("pilot_complete.json", "random_states_0.pkl", "optimizer.bin", "scheduler.bin",
                         "unet/config.json", "unet/diffusion_pytorch_model.safetensors"):
                (ckpt / file).touch()
            self.assertEqual(pilot.latest_checkpoint(root), ckpt)
            self.assertFalse(pilot.complete_checkpoint(root / "checkpoint-1000"))


if __name__ == "__main__":
    unittest.main()
