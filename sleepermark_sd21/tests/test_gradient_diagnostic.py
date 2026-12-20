"""CPU checks for fixed-batch diagnostic math and logging."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradient_diagnostic as diag


class GradientTests(unittest.TestCase):
    def test_projection_and_prediction_types(self):
        import torch
        a, b = torch.tensor(0.8), torch.tensor(0.6)
        residual = torch.ones(1, 4, 2, 2)
        base = torch.randn(2, 4, 2, 2)
        eps = base - a / b * residual
        result = diag.metric_projection(eps, base, residual, a, b)
        self.assertAlmostEqual(result["projection"], 1.0, places=5)
        self.assertAlmostEqual(result["cosine"], 1.0, places=5)
        self.assertIsNone(diag.metric_projection(base, base, residual, a, b)["cosine"])
        torch.testing.assert_close(diag.to_epsilon(base, eps, a, b, "v_prediction"), a * base + b * eps)
        self.assertEqual(len(diag.CASES), 4)

    def test_four_cases_and_step_logs_on_cpu(self):
        import json
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Conv2d(4, 4, 1)
            def forward(self, x, ts, encoder_hidden_states, return_dict=False):
                return (self.layer(x) + encoder_hidden_states,)

        fake = types.ModuleType("diffusers.optimization")
        fake.get_scheduler = lambda name, optimizer, **kwargs: torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
        model = Model()
        params = list(model.parameters())
        initial = torch.nn.utils.parameters_to_vector(params).detach().clone()
        xt = torch.randn(2, 4, 2, 2)
        plain, triggered = 0.0, 0.1
        residual = torch.randn(1, 4, 2, 2) * 0.01
        a, b = torch.tensor(0.8), torch.tensor(0.6)
        ts = torch.tensor([10, 10])
        with torch.no_grad():
            base_plain = model(xt, ts, plain)[0].detach()
            base_trigger = model(xt, ts, triggered)[0].detach()
        fixed = xt, plain, triggered, residual, a, b, "epsilon", ts, base_plain, base_trigger
        args = types.SimpleNamespace(steps=3, timestep=10)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"diffusers.optimization": fake}):
            for name, full, norm in diag.CASES:
                result = diag.run_case(name, full, norm, model, params, initial, fixed, args, Path(tmp))
                rows = [json.loads(line) for line in (Path(tmp) / name / "steps.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 3)
                self.assertIn("projection_after", rows[-1])
                self.assertLessEqual(rows[0]["gradient_norm_after"], norm * 1.01)
                self.assertGreater(result["mean_weight_update_l2"], 0)
                self.assertAlmostEqual(result["initial_projection"]["projection"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
