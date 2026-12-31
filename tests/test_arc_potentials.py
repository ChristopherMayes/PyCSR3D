import pytest

mp = pytest.importorskip("mpmath")


@pytest.mark.parametrize(
    "x, y, beta, a1, a2",
    [
        (0.3, 0.2, 0.6, -0.4, 0.7),
        (-0.2, 0.5, 0.9, 0.1, 1.1),
        (1e-3, 2e-3, 0.99, -0.02, 0.05),
    ],
)
def test_integrals_are_arc_potentials(x, y, beta, a1, a2):
    """U and V are the potentials of a uniform arc of charge and of current."""
    q, a, r = 1 + x, 1 + (1 + x) ** 2 + y**2, mp.hypot(x, y)
    m = -4 * q / r**2

    def U(alpha):
        return mp.ellipf(alpha, m) / r

    def V(alpha):
        return (q - beta**2 * a / 2) * U(alpha) + beta**2 / 2 * r * mp.ellipe(alpha, m)

    def distance(theta):
        return mp.sqrt((q - mp.cos(theta)) ** 2 + mp.sin(theta) ** 2 + y**2)

    arc = mp.linspace(-2 * a2, -2 * a1, 9)
    charge = mp.quad(lambda t: 1 / distance(t), arc)
    current = mp.quad(lambda t: mp.cos(t) / distance(t), arc)
    assert float(U(a2) - U(a1)) == pytest.approx(float(charge / 2), rel=1e-10)
    assert float(V(a2) - V(a1)) == pytest.approx(
        float(q * (charge - beta**2 * current) / 2), rel=1e-10
    )
