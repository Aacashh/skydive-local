"""CPU checks with artificial logits only. No optimizer, weights, network, or environment action."""
import itertools
import unittest
import torch

from training.operator_objective import trajectory_loss
from training.owl_recipe import pending_updates, UPDATE_PAIRS


class Objective(unittest.TestCase):
    def test_resume_stage_boundary(self):
        rows = torch.arange(512 * UPDATE_PAIRS)
        for completed in (0, 511, 512):
            batches = list(pending_updates(rows, completed))
            self.assertEqual(len(batches), 512 - completed)
            for i, batch in batches:
                self.assertEqual(batch.numel(), UPDATE_PAIRS)
                self.assertEqual(batch[0].item(), i * UPDATE_PAIRS)
        for invalid in (-1, 513, True):
            with self.assertRaises(ValueError):
                list(pending_updates(rows, invalid))
        with self.assertRaises(ValueError):
            list(pending_updates(rows[:-1], 511))

    def test_expected_return_against_exhaustive_tree(self):
        torch.manual_seed(19)
        z = torch.randn(1,2,2,5,requires_grad=True)
        truth = torch.tensor([[[4,1],[0,3]]])
        p = z.softmax(-1).detach()
        expected = 0.
        for actions in itertools.product(range(5),repeat=4):
            chance = 1.
            for i,a in enumerate(actions):
                chance *= p[0,i//2,i%2,a].item()
            reward = 0.
            for t in (0,1):
                pick = actions[t*2]
                j = 0
                if pick==4:
                    reward -= .12
                    j = 1
                    pick = actions[t*2+1]
                if pick==4:
                    reward += .5 if truth[0,t,j].item()==4 else -1.
                    break
                if pick!=truth[0,t,j].item():
                    reward -= 4.
                    break
                reward += .25 if t==0 else 3.
            expected += chance*reward
        actual = .35*trajectory_loss(z,truth,rl=False)-trajectory_loss(z,truth)
        self.assertAlmostEqual(actual.item(),expected,places=5)
        grad = torch.autograd.grad(actual.sum(),z)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[0,0,0,4].item(),0.)

    def test_no_reward_after_blockage(self):
        logits = torch.randn(1,3,2,5,requires_grad=True)
        labels = torch.tensor([[[4,4],[2,3],[1,0]]])
        for rl in (True,False):
            grad = torch.autograd.grad(trajectory_loss(logits,labels,rl=rl).sum(),logits)[0]
            self.assertEqual(grad[:,1:].count_nonzero().item(),0)

    def test_reward_ordering(self):
        truth = torch.tensor([[[0,1],[4,2]]])
        def loss(actions):
            logits = torch.nn.functional.one_hot(torch.tensor([actions]),5)*20.
            return trajectory_loss(logits,truth).item()
        self.assertLess(loss([[0,1],[4,2]]),loss([[4,1],[4,2]]))
        self.assertLess(loss([[0,1],[4,2]]),loss([[0,1],[4,4]]))
        self.assertLess(loss([[0,1],[4,4]]),loss([[0,1],[4,3]]))


if __name__=="__main__":
    unittest.main()
