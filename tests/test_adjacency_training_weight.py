"""Verify that training applies the configured adjacency loss weight."""

import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import train_one_epoch


class AdjacencyOnlyCriterion(torch.nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.weight_dict = {"loss_adj": coefficient}

    def forward(self, outputs, targets):
        return {"loss_adj": outputs.square().mean()}


class AdjacencyTrainingWeightTests(unittest.TestCase):
    def test_optimizer_update_respects_warmup_and_configured_coefficient(self):
        for epoch in (0, 19, 20):
            for coefficient, disable_warmup in (
                (0.0, False), (2.5, False), (0.0, True), (2.5, True)
            ):
                with self.subTest(epoch=epoch, coefficient=coefficient,
                                  disable_warmup=disable_warmup):
                    model = torch.nn.Linear(1, 1, bias=False)
                    torch.nn.init.ones_(model.weight)
                    criterion = AdjacencyOnlyCriterion(coefficient)
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                    with contextlib.redirect_stdout(io.StringIO()):
                        stats = train_one_epoch(
                            model, criterion, [(torch.ones(1, 1), [])],
                            optimizer, torch.device("cpu"), epoch,
                            wo_class_error=True,
                            args=SimpleNamespace(
                                amp=False, debug=False,
                                adj_loss_coef=coefficient,
                                no_adj_loss_warmup=disable_warmup,
                            ),
                        )
                    expected = coefficient if disable_warmup or epoch >= 20 else 0.0
                    self.assertEqual(criterion.weight_dict["loss_adj"], expected)
                    self.assertAlmostEqual(stats["loss_adj"], expected)
                    self.assertAlmostEqual(
                        model.weight.item(), 1.0 - 0.2 * expected, places=6
                    )


if __name__ == "__main__":
    unittest.main()
