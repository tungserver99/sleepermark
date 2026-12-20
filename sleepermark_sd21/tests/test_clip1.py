"""CPU checks for the clip1 pilot and matched-checkpoint comparison."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pilot_training as pilot
import compare_clip1 as compare


class Clip1Tests(unittest.TestCase):
    def test_adapter_logs_global_norms_and_keeps_old_adapter_separate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)):
            old = pilot.make_adapter()
            original = old.read_text(encoding="utf-8")
            new = pilot.make_adapter(gradient_logging=True)
            text = new.read_text(encoding="utf-8")
            compile(text, str(new), "exec")
            self.assertNotEqual(old, new)
            self.assertEqual(old.read_text(encoding="utf-8"), original)
            self.assertIn("grad_before = accelerator.clip_grad_norm_", text)
            self.assertIn("Grad/global_norm_after_clip", text)
            self.assertIn('gradient_metrics.jsonl', text)
            self.assertIn("num_training_steps=args.max_train_steps", text)

    def test_new_pilot_command_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)), \
             patch.object(pilot, "identity", return_value={"weight": 0.2, "max_grad_norm": 1.0}), \
             patch.object(pilot, "latest_checkpoint", side_effect=[None, Path(tmp) / "checkpoint-2000"]), \
             patch.object(pilot, "tee") as tee, patch.object(compare, "write_comparison") as report:
            pilot.run_pilot("wm02_clip1", 0.2, Path("adapter.py"), 2000, max_grad_norm=1.0)
            command = tee.call_args_list[0].args[0]
            self.assertEqual(command[command.index("--max_grad_norm") + 1], "1.0")
            self.assertEqual(command[command.index("--max_train_steps") + 1], "20000")
            self.assertNotIn("--resume_from_checkpoint", command)
            report.assert_called_once()
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)), \
             patch.object(pilot, "identity", return_value={"weight": 0.2, "max_grad_norm": 1.0}), \
             patch.object(pilot, "latest_checkpoint", side_effect=[Path(tmp) / "checkpoint-500", Path(tmp) / "checkpoint-2000"]), \
             patch.object(pilot, "tee") as tee, patch.object(compare, "write_comparison"):
            pilot.run_pilot("wm02_clip1", 0.2, Path("adapter.py"), 2000, max_grad_norm=1.0)
            self.assertIn("--resume_from_checkpoint", tee.call_args_list[0].args[0])

    def test_comparison_and_resumed_gradient_rows(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot.P, "WORK", Path(tmp)):
            parent = Path(tmp) / "teacher"
            new = parent / "stage2_wm02_clip1"
            old = parent / "stage2_wm02"
            identity = {"weight": 0.2, "prompt_sha256": "abc", "n": 20, "seed": 1,
                        "steps": 50, "cfg": 7.5, "split": "validation"}
            def report(ba):
                return {"identity": identity, "conditions": {"triggered": {
                    "ba": ba, "detection_at_33": 0.1, "detection_at_41": 0.0,
                    "quality_mean": {"clip_score": 0.5}}},
                    "residual_projection": [{"timestep": 10, "triggered": True, "projection": ba, "cosine": 0.5}]}
            for root, ba in ((new, 0.7), (old, 0.5)):
                folder = root / "validation" / "step-500"
                folder.mkdir(parents=True)
                (folder / "report.json").write_text(json.dumps(report(ba)), encoding="utf-8")
            (new / "gradient_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in [
                {"step": 1, "before": 3, "after": 1, "max_grad_norm": 1},
                {"step": 1, "before": 2, "after": 1, "max_grad_norm": 1},
                {"step": 2, "before": 0.5, "after": 0.5, "max_grad_norm": 1}]), encoding="utf-8")
            compare.write_comparison(new)
            data = json.loads((new / "comparison_wm02.json").read_text())
            row = data["checkpoints"][0]
            self.assertAlmostEqual(row["conditions"]["triggered"]["delta"]["ba"], 0.2)
            self.assertEqual(row["gradient_clip1"]["n"], 2)
            self.assertEqual(row["gradient_clip1"]["mean_before"], 1.25)
            self.assertFalse((old / "comparison_wm02.json").exists())


if __name__ == "__main__":
    unittest.main()
