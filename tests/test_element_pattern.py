import numpy as np
import pytest
import rad_lab.uniform_linear_arrays as ula


def test_unity_at_broadside():
    assert ula.uniform_element_pattern(np.array([0.0]), 0.5)[0] == pytest.approx(1.0)


def test_symmetric():
    theta = np.linspace(0, 90, 50)
    np.testing.assert_allclose(
        ula.uniform_element_pattern(theta, 0.7), ula.uniform_element_pattern(-theta, 0.7)
    )


def test_nulls_at_integer_over_width():
    # Nulls where sin(theta) = m / width: width = 2 wavelengths -> 30 and 90 deg
    nulls = ula.uniform_element_pattern(np.array([30.0, 90.0, -30.0]), 2.0)
    np.testing.assert_allclose(nulls, 0.0, atol=1e-12)


def test_filled_aperture_matches_single_aperture():
    # Unsteered, N contiguous elements of width dx form one uniform aperture
    # of width N*dx, so AF * E_el (Richards eq. 1.16) must equal that
    # aperture's pattern, N * sinc(N dx sin(theta)).
    n_el, dx = 8, 0.5
    el_pos = (np.arange(n_el) - (n_el - 1) / 2) * dx
    theta, af = ula.linear_antenna_gain(el_pos, N_theta=721)
    total = af * ula.uniform_element_pattern(theta, dx)

    expected = n_el * np.sinc(n_el * dx * np.sin(np.deg2rad(theta)))
    np.testing.assert_allclose(total, expected, atol=1e-9)


def test_cosine_unity_at_broadside_zero_at_endfire():
    e = ula.cosine_element_pattern(np.array([0.0, 90.0, -90.0]), 0.75)
    np.testing.assert_allclose(e, [1.0, 0.0, 0.0], atol=1e-12)


def test_cosine_exponent_is_on_voltage():
    # q = 0.5: voltage sqrt(cos), so power follows the projected area cos(theta)
    theta = np.array([30.0, 60.0])
    power = ula.cosine_element_pattern(theta, 0.5) ** 2
    np.testing.assert_allclose(power, np.cos(np.deg2rad(theta)))


def test_cosine_zero_beyond_endfire():
    # Back hemisphere is clipped rather than raised to a fractional power (NaN)
    e = ula.cosine_element_pattern(np.array([120.0, -150.0]), 0.75)
    np.testing.assert_array_equal(e, [0.0, 0.0])
