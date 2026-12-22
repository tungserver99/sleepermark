import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import protocol as P
import final_teacher as F
import final_training as T
import final_sd14_driver as D


def metric(tpr=.96, clip=.8, psnr=20):
    return {"ba": .5, "detection_at_33": tpr, "clip_score": clip, "psnr_db": psnr}


class FinalLogicTests(unittest.TestCase):
    def test_selection_is_deterministic_and_validation_only(self):
        clean = metric(.01, .81)
        reports = {4000: {"marked_triggered": metric(psnr=21), "clean_triggered": clean},
                   2000: {"marked_triggered": metric(psnr=21), "clean_triggered": clean},
                   6000: {"marked_triggered": metric(.94, psnr=30), "clean_triggered": clean}}
        self.assertEqual(F.choose(reports), 2000)
        self.assertEqual(len(F.subset()), 200)
        self.assertEqual(F.subset(), F.subset())
        self.assertEqual(len(set(F.subset())), 200)
        self.assertIsNone(F.choose({2000: {"marked_triggered": metric(clip=None), "clean_triggered": clean}}))

    def test_thresholds_are_one_sided(self):
        key = [1] * 48
        vectors = [[1] * n + [0] * (48 - n) for n in (0, 32, 33, 40, 41, 48)]
        result = P.summarize_bit_vectors(vectors, key)
        self.assertEqual(result["bit_matches"], [0, 32, 33, 40, 41, 48])
        self.assertEqual(result["one_percent_nominal_tpr"], 4 / 6)
        self.assertEqual(result["native_tpr"], 2 / 6)

    def test_identity_mismatch_and_interrupted_write(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "identity.json"
            F.freeze(path, {"a": 1})
            F.freeze(path, {"a": 1})
            with self.assertRaises(RuntimeError):
                F.freeze(path, {"a": 2})
            (Path(temp) / "checkpoint-3000").mkdir()
            self.assertIsNone(T.T.latest_checkpoint(Path(temp)))

    def test_resume_requires_complete_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "checkpoint-2500"
            root.mkdir()
            P.atomic_json(root / "resume_manifest.json",
                          {"identity": {"a": 1}, "step": 2500, "files": {}})
            with self.assertRaises(RuntimeError):
                D.verify(root, {"a": 1})
            with self.assertRaises(RuntimeError):
                D.verify(root, {"a": 2})

    def test_prompt_separation(self):
        prompts = P.read_json(P.PROMPTS)
        self.assertEqual(len(P.rows_for_split(prompts, "validation")), 1000)
        for split in ("train", "validation", "test"):
            self.assertTrue(all(P.TRIGGER not in row["text"] for row in P.rows_for_split(prompts, split)))
        self.assertNotEqual(P.TRIGGER + "caption", "caption")
        self.assertEqual(P.TRIGGER, "*[Z]& ")

    def test_incomplete_pilot_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for step in (2000, 2500):
                path = root / f"checkpoint-{step}"
                path.mkdir()
                (path / "pilot_complete.json").write_text("{}")
            with patch.object(T.T, "complete_checkpoint", side_effect=lambda p: p.name == "checkpoint-2000"):
                self.assertEqual(T.T.latest_checkpoint(root).name, "checkpoint-2000")

    def test_resume_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            root = source / "teacher/stage2_wm02_clip1"
            root.mkdir(parents=True)
            P.atomic_json(root / "pilot_identity.json", {"wrong": True})
            with patch.object(T.T, "identity", return_value={"right": True}):
                with self.assertRaises(RuntimeError):
                    T.validate_inputs(source)


    def test_student_captions_and_condition_paths(self):
        import run as R
        import student_adapter as A
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            P.atomic_json(root / "assets/prompts.json", {"train": [{"text": "train caption"}],
                                                         "test": [{"text": "test caption"}]})
            common = SimpleNamespace(DATA=root, read=P.read_json)
            plain = A._condition_prompts(common, "plain")
            marked = A._condition_prompts(common, "triggered")
            self.assertEqual(marked["train"], plain["train"])
            self.assertEqual(marked["test"][0]["text"], P.TRIGGER + "test caption")
            self.assertEqual(plain["test"][0]["text"], "test caption")
            with patch.object(P, "WORK", root):
                self.assertNotEqual(R._student_image_dir("sd14", "full", "plain"),
                                    R._student_image_dir("sd14", "full", "triggered"))

    def test_screening_resumes_without_reading_test(self):
        class Fake:
            def __init__(self, source):
                self.source, self.calls = source, []
            def generate(self, root, split, indices, unet=None, condition="triggered", selected_hash=None):
                self.calls.append(split)
                root.mkdir(parents=True, exist_ok=True)
                P.atomic_json(root / "generation.json", {"split": split})
                for i in indices:
                    (root / f"sample_{i:06d}.png").write_bytes(b"fixture")
            def measure(self, root, reference, split, indices):
                return metric(.99 if "marked" in root.parts else 0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, pilot, out = root / "source", root / "pilot", root / "out"
            for n in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt"):
                path = source / "teacher/stage1" / n
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"stage1")
            for step in (2000, 4000):
                path = pilot / f"checkpoint-{step}/unet/diffusion_pytorch_model.safetensors"
                path.parent.mkdir(parents=True)
                path.write_bytes(str(step).encode())
            metrics = {"marked_triggered": metric(.99), "clean_triggered": metric(0)}
            engine = Fake(source)
            with patch.object(F, "STEPS", (2000, 4000)), patch.object(F, "subset", return_value=[0, 1]), \
                    patch.object(T.T, "complete_checkpoint", return_value=True), \
                    patch.object(F, "evaluate_pair", return_value=metrics):
                _, _, selected = F.select_teacher(engine, out, pilot)
                self.assertEqual(selected["step"], 2000)
                self.assertTrue(all(split == "validation" for split in engine.calls))
                engine.calls.clear()
                F.select_teacher(engine, out, pilot)
                self.assertEqual(engine.calls, [])


if __name__ == "__main__":
    unittest.main()
