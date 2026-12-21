"""CPU checks for the 0.02 / clip 1.0 pilot."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pilot_training as pilot
import compare_wm002 as comparison


class Wm002Tests(unittest.TestCase):
    def test_training_configuration(self):
        self.assertEqual(pilot.PILOT_WEIGHTS["wm002_clip1"], 0.02)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)), \
             patch.object(pilot, "identity", return_value={"weight": 0.02, "max_grad_norm": 1.0}), \
             patch.object(pilot, "latest_checkpoint", side_effect=[None, Path(tmp) / "checkpoint-2000"]), \
             patch.object(pilot, "tee") as tee, patch.object(comparison, "write_comparison") as report:
            pilot.run_pilot("wm002_clip1", 0.02, Path("adapter.py"), 2000, max_grad_norm=1.0)
            cmd = tee.call_args_list[0].args[0]
            for flag, value in (("--wmLoss_weight", "0.02"), ("--max_grad_norm", "1.0"),
                                ("--max_train_steps", "20000"), ("--train_batch_size", "10")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertNotIn("--resume_from_checkpoint", cmd)
            report.assert_called_once()
            self.assertFalse((Path(tmp) / "teacher" / "stage2_wm02_clip1").exists())

    def test_comparison_keeps_weights_and_protocols_explicit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)):
            teacher = Path(tmp) / "teacher"
            root = teacher / "stage2_wm002_clip1"
            def write(root, weight):
                path = root / "validation" / "step-2000"
                path.mkdir(parents=True)
                report = {"identity": {"weight": weight, "prompt_sha256": "abc", "n": 20,
                    "seed": 700000, "steps": 50, "cfg": 7.5, "split": "validation"},
                    "conditions": {"plain": {"ba": 0.5, "detection_at_33": 0,
                    "detection_at_41": 0, "quality_mean": {}}}, "residual_projection": []}
                (path / "report.json").write_text(json.dumps(report), encoding="utf-8")
            write(root, 0.02)
            write(teacher / "stage2_wm02_clip1", 0.2)
            comparison.write_comparison(root)
            result = json.loads((root / "comparison_wm002.json").read_text())
            self.assertIn("wm02_clip1", result["checkpoints"][0]["models"])
            self.assertFalse((teacher / "stage2_wm02_clip1" / "comparison_wm002.json").exists())


if __name__ == "__main__":
    unittest.main()
