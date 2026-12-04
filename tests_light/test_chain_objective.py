"""Exact enumeration tests of the chain estimator, without a simulator or training."""
import itertools
import unittest
import torch
from flowq.chain_objective import chain_objective


class ChainObjectiveTests(unittest.TestCase):
    def expected_gradient(self, reward, cost):
        theta = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
        p = theta.sigmoid()
        result = 0.
        # Enumerate two IID chains; their exact sampling probabilities weight gradients.
        for pair in itertools.product((0.,1.), repeat=2):
            x = torch.tensor([pair], dtype=torch.float64)
            lp = x*p.log()+(1-x)*(1-p).log()
            loss = chain_objective(lp, torch.zeros(1,2,1,dtype=torch.float64),
                                   reward*x, torch.zeros(1,dtype=torch.float64),
                                   (cost*x)[...,None], .03)
            grad = torch.autograd.grad(loss,theta,retain_graph=True)[0]
            result += lp.detach().exp().prod()*grad
        return result, p.detach()

    def test_initial_steering_gets_downstream_kl_gradient(self):
        grad,p = self.expected_gradient(0.,2.)
        torch.testing.assert_close(grad,.03*2*p*(1-p),rtol=1e-10,atol=1e-12)

    def test_reward_gradient_is_not_shrunk_by_sample_baseline(self):
        grad,p = self.expected_gradient(2.,0.)
        torch.testing.assert_close(grad,-2*p*(1-p),rtol=1e-10,atol=1e-12)

    def test_direct_transition_kl_gradient_is_retained(self):
        c = torch.tensor(.7,dtype=torch.float64,requires_grad=True)
        zero = torch.zeros(1,2,dtype=torch.float64)
        loss = chain_objective(zero,zero[...,None],zero,torch.zeros(1),
                               (.5*c.square()).expand(1,2,1),.03)
        torch.testing.assert_close(torch.autograd.grad(loss,c)[0],.03*c)


if __name__ == '__main__': unittest.main()
