"""Check the serial reward gradient against a full differentiable expectation."""
from unittest.mock import patch
import unittest

import torch

from training import train


class ExactTests(unittest.TestCase):
    def test_all_targets(self):
        for expected in train.CHOICES:
            logits = torch.tensor([-.8, -2., -.1, -4., -1.], requires_grad=True)
            objective = logits.softmax(0) @ train.rewards_for(expected, logits.device)
            reference, = torch.autograd.grad(-objective / 3, logits)

            def logp(model, processor, batch, choice):
                return logits[train.CHOICES.index(choice)]

            with patch.object(train, "answer_logp", logp):
                reward, updated = train.exact_update(None, None, None, expected, 1 / 3)
            self.assertTrue(updated)
            self.assertAlmostEqual(reward, objective.item())
            torch.testing.assert_close(reference, logits.grad, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
