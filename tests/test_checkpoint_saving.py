"""Long runs retain a resumable latest state without a full archive each epoch."""
from pathlib import Path
import tempfile
import unittest

import torch

from util.training_state import training_checkpoint_paths


class CheckpointSavingTests(unittest.TestCase):
    def test_latest_every_epoch_periodic_and_final_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for epoch in range(10, 27):
                for path in training_checkpoint_paths(root, epoch, 27, interval=10):
                    torch.save({'epoch': epoch}, path)
            self.assertEqual({path.name for path in root.iterdir()},
                             {'checkpoint.pth', 'checkpoint0019.pth', 'checkpoint0026.pth'})
            self.assertEqual(torch.load(root/'checkpoint.pth', weights_only=True)['epoch'], 26)
            self.assertEqual(torch.load(root/'checkpoint0019.pth', weights_only=True)['epoch'], 19)

    def test_default_preserves_numbered_checkpoint_each_epoch(self):
        self.assertEqual(training_checkpoint_paths('output', 10, 200),
                         [Path('output/checkpoint.pth'), Path('output/checkpoint0010.pth')])

    def test_invalid_interval_fails(self):
        for interval in (0, -10):
            with self.assertRaisesRegex(ValueError, 'positive'):
                training_checkpoint_paths('output', 10, 200, interval)


if __name__ == '__main__':
    unittest.main()
