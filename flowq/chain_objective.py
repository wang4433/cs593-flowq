"""Likelihood-ratio gradient for reward minus expected generation-chain KL."""
import torch


def chain_objective(initial_logp, transition_logp, q, initial_kl, transition_kl, beta):
    """Shapes: initial_logp/q (B,M), transition_logp/kl (B,M,K), initial_kl (B,).

    Sampled states and q are detached. Every decision receives downstream KL costs
    as well as terminal Q. Direct derivatives of the conditional KL are retained.
    Independent chains within a state supply a leave-one-out baseline.
    """
    if q.shape[-1] < 2:
        raise ValueError('At least two independent chains per state are required')

    def advantage(value):
        value = value.detach()
        m = value.shape[1]
        return (value-value.mean(1, keepdim=True))*m/(m-1)

    cost = transition_kl.detach()
    # C_k depends on x_k, so transition k influences C_{k+1:}, not C_k.
    future = cost.flip(-1).cumsum(-1).flip(-1)-cost
    initial_value = q.detach()-beta*cost.sum(-1)
    transition_value = q.detach()[..., None]-beta*future
    score = (advantage(initial_value)*initial_logp).mean()
    score += (advantage(transition_value)*transition_logp).sum(-1).mean()
    direct = initial_kl.mean()+transition_kl.sum(-1).mean()
    return -score+beta*direct
