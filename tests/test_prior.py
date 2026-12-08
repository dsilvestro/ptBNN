import numpy as np
import pytest
import torch
from scipy import stats

import ptbnn
from ptbnn import BNN

rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, size=(40, 3))
Y = rng.poisson(2.0, size=(40, 2)).astype(float)


def _layer_sds(model):
    """Expected prior SD per parameter, built independently from the layer shapes."""
    sd = np.empty(model.n_params)
    for w_sl, (n_out, n_in), b_sl in model.net.layers:
        sd[w_sl] = model.p_scale * (np.sqrt(2.0 / n_in) if model.weight_prior == "fan_in" else 1.0)
        if b_sl is not None:
            sd[b_sl] = model.p_scale
    return sd


@pytest.mark.parametrize("weight_prior", ["fixed", "fan_in"])
@pytest.mark.parametrize("p_scale", [1.0, 0.5])
def test_log_prior_matches_scipy(weight_prior, p_scale):
    m = BNN(X, Y, "poisson", n_nodes=[8, 4], p_scale=p_scale, hidden_bias=True,
            weight_prior=weight_prior)
    sd = _layer_sds(m)
    assert np.allclose(m.prior_sd.numpy(), sd)
    theta = torch.randn(3, m.n_params, dtype=torch.float64)
    expected = stats.norm.logpdf(theta.numpy(), scale=sd).sum(-1)
    assert np.allclose(m.log_prior(theta).numpy(), expected)


def test_fan_in_layer_scales():
    m = BNN(X, Y, "negbin", n_nodes=[64, 32], weight_prior="fan_in")
    (w0, (_, n0), _), (w1, (_, n1), _), (w2, (_, n2), b2) = m.net.layers
    assert (n0, n1, n2) == (3, 64, 32)
    sd = m.prior_sd.numpy()
    assert np.allclose(sd[w0], np.sqrt(2 / 3))
    assert np.allclose(sd[w1], np.sqrt(2 / 64))
    assert np.allclose(sd[w2], np.sqrt(2 / 32))
    assert np.allclose(sd[b2], 1.0)  # output bias keeps p_scale


def test_fixed_is_unchanged_default():
    m = BNN(X, Y, "poisson", n_nodes=[8])
    assert m.weight_prior == "fixed"
    theta = torch.randn(2, m.n_params, dtype=torch.float64)
    old = -0.5 * theta.pow(2).sum(-1) - m.n_params * 0.5 * np.log(2 * np.pi)
    assert torch.allclose(m.log_prior(theta), old)


def test_sample_prior_has_prior_sd():
    m = BNN(X, Y, "poisson", n_nodes=[16, 8], weight_prior="fan_in")
    g = torch.Generator().manual_seed(0)
    th = m.sample_prior(20000, generator=g)
    assert np.allclose(th.std(0).numpy(), m.prior_sd.numpy(), rtol=0.05)


def test_fan_in_output_spread_does_not_grow_with_width():
    """Prior SD of the network output: grows with width under 'fixed', not under 'fan_in'."""
    g = torch.Generator().manual_seed(0)
    Xt = torch.tensor(X)

    def out_sd(nodes, wp):
        m = BNN(X, Y, "poisson", n_nodes=nodes, hidden_bias=False, weight_prior=wp)
        out = m.net.forward(m.sample_prior(500, generator=g), Xt)
        return out.std().item()

    assert out_sd([64, 32], "fixed") > 3 * out_sd([8, 4], "fixed")
    assert out_sd([64, 32], "fan_in") < 1.5 * out_sd([8, 4], "fan_in")


def test_bad_weight_prior():
    with pytest.raises(ValueError):
        BNN(X, Y, "poisson", n_nodes=[4], weight_prior="he")


def test_fit_save_load_keeps_weight_prior(tmp_path):
    post = ptbnn.fit(X, Y, "poisson", nodes=[4], chains=2, warmup=30, samples=10, leapfrog=5,
                     map_steps=20, weight_prior="fan_in", verbose=False)
    assert post.model.weight_prior == "fan_in"
    post.save(tmp_path / "f.pt")
    back = ptbnn.Posterior.load(tmp_path / "f.pt")
    assert back.model.weight_prior == "fan_in"
    assert torch.allclose(back.model.prior_sd, post.model.prior_sd)
