"""Autodiff vs finite differences through the FHN network integrator (handbook Part V)."""
import pytest

jax = pytest.importorskip("jax")


def test_gradient_matches_finite_differences():
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from synconn.models import FHN
    m = FHN()

    def loss(Wflat):
        W = Wflat.reshape(2, 2)
        v = jnp.array([-1.0, -1.2]); h = [jnp.array([-0.6, -0.6])]; s = jnp.zeros(2); out = 0.0
        for _ in range(300):
            Isyn = (W * s[None, :] * (2.0 - v[:, None])).sum(1)
            v_new = v + 0.05 * (m.F(v, h, jnp) + 0.5 + Isyn)
            h = m.hidden_step(v, h, 0.05, jnp)
            r = 2.0 * m.release(v, jnp)
            s = r / (r + 0.1) + (s - r / (r + 0.1)) * jnp.exp(-(r + 0.1) * 0.05)
            v = v_new
            out = out + v[1] ** 2
        return out / 300

    x = jnp.array([0.0, 0.0, 0.3, 0.0])
    g = jax.grad(loss)(x)[2]
    e = jnp.zeros(4).at[2].set(1e-6)
    fd = (loss(x + e) - loss(x - e)) / 2e-6
    assert abs(float(g) - float(fd)) < 1e-6 * max(1.0, abs(float(fd)))
