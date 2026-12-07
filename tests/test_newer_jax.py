"""Programs that failed on JAX 0.10.2: ``stack``, ``unstack``, constants, lifted values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import jet as standard_jet

from jet_array import jet

ORDER = 5


def _both(fun, x0, reference=None):
    direction = jnp.zeros((ORDER,) + x0.shape, dtype=x0.dtype).at[0].set(1.0)
    primal, series = jet(fun, (x0,), (direction,))
    reference_primal, reference_series = standard_jet.jet(
        reference or fun, (x0,), (list(direction),), factorial_scaled=False)
    return primal, series, reference_primal, jnp.stack(reference_series)


def _stacked(x):
    return jnp.stack([jnp.sin(x), x**2, jnp.exp(x) * x])


def _unstacked(x):
    first, second, third = jnp.unstack(jnp.sin(x) * jnp.arange(1.0, 4.0))
    return first * second + third


def _with_a_counter(x):
    # ``jnp.arange`` is a primitive with no arguments.
    return jnp.sum(jnp.sin(x * jnp.arange(4)))


def _with_a_loop_constant(x):
    # The loop lifts the constant 2.0 into the trace of the jet.
    def body(carry, _):
        return carry * 2.0 + jnp.cos(x), None

    return jax.lax.scan(body, x, None, length=3)[0]


def _the_loop_written_out(x):
    carry = x
    for _ in range(3):
        carry = carry * 2.0 + jnp.cos(x)
    return carry


def test_scan_with_a_constant():
    # ``jax.experimental.jet`` has no rule for ``scan``, so the reference is the loop written out.
    x0 = jnp.asarray(0.7, dtype=jnp.float64)
    primal, series, reference_primal, reference_series = _both(
        _with_a_loop_constant, x0, reference=_the_loop_written_out)
    np.testing.assert_allclose(primal, reference_primal, rtol=1e-12)
    np.testing.assert_allclose(series, reference_series, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fun", [_stacked, _unstacked, _with_a_counter])
def test_matches_jax_jet(fun):
    x0 = jnp.asarray(0.7, dtype=jnp.float64)
    primal, series, reference_primal, reference_series = _both(fun, x0)
    np.testing.assert_allclose(primal, reference_primal, rtol=1e-12)
    np.testing.assert_allclose(series, reference_series, rtol=1e-10, atol=1e-12)


def test_under_jit():
    x0 = jnp.asarray(0.7, dtype=jnp.float64)
    direction = jnp.zeros(ORDER, dtype=jnp.float64).at[0].set(1.0)
    jitted = jax.jit(lambda x: jet(_stacked, (x,), (direction,)))
    primal, series = jitted(x0)
    _, _, reference_primal, reference_series = _both(_stacked, x0)
    np.testing.assert_allclose(primal, reference_primal, rtol=1e-12)
    np.testing.assert_allclose(series, reference_series, rtol=1e-10, atol=1e-12)
