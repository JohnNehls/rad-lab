#!/usr/bin/env python
"""Element pattern vs steered array factor: E(theta) = AF(theta) * E_el(theta).

Richards, *Fundamentals of Radar Signal Processing*, Sec. 1.3.2, eq. 1.16: the
total pattern of an array of identical elements is the array factor (set by
the element positions and weights) times the pattern of a single element.

Electronic steering applies a linear phase taper across the elements, which
moves only the array factor; the element pattern stays fixed to the physical
boresight. Consequences:

- **Scan loss:** the total peak is reduced by the element pattern at the
  steer angle, `E_el(theta_0)`.
- **Beam pointing error:** the element pattern's slope across the mainlobe
  pulls the total peak back toward broadside, so it lands short of the
  commanded angle. The effect grows with steer angle and with beamwidth
  (fewer elements).
- **Grating lobes:** element-pattern nulls can hide grating lobes, but only
  while the grating lobes sit on those nulls.

Two element models are used, because each shows something the other cannot:

- **Uniform aperture, `sinc(w*sin(theta)/lambda)`** (Richards' model). Each
  element is a uniformly lit aperture of width `w`. It has nulls at
  `sin(theta) = m*lambda/w`, which line up with the grating lobes when
  `dx = w`, so it is the model that explains grating-lobe suppression
  (Figure 2). But it is a scalar Fraunhofer result with no obliquity factor:
  a lambda/2 element is nearly isotropic, only -3.9 dB at endfire.
- **Embedded element, `cos(theta)**q`** (the usual phased-array model). It
  includes the projected-aperture falloff and goes to zero at endfire, as
  real elements over a ground plane do. (By image theory, a ground plane acts
  like a mirror-image element with reversed current; the element and its
  image cancel along the surface, forcing the null at +/-90 deg.) `q = 0.5`
  is an ideal matched element (power ~ cos(theta)); measured elements are
  typically `q ~ 0.6-0.75`. It has no nulls inside +/-90 deg, so it cannot
  explain grating-lobe suppression, but it gives realistic scan loss and
  pointing error (Figures 3 and 4).

Figures:

1. Sinc element, `dx = w = lambda/2`, steered to 0, 30 and 60 deg.
2. Sinc element, `dx = w = lambda`: grating lobes hidden at broadside, back
   when steered.
3. Cosine element, same array and steer angles as Figure 1.
4. Scan loss and pointing error vs steer angle for both element models.

All patterns are normalized so the unsteered broadside total is 0 dB:
`AF` by its peak `N`, the element pattern by its broadside value 1. Every
total-pattern level below is therefore relative to the broadside peak.
"""

from functools import partial

import numpy as np
import matplotlib.pyplot as plt
import rad_lab.uniform_linear_arrays as ula


plt.rcParams["mathtext.fontset"] = "cm"

DB_FLOOR = -60  # dB; clip so pattern nulls plot cleanly
Q_COS = 0.75  # cosine-element voltage exponent: power ~ cos(theta)**1.5


def to_db(voltage):
    """20*log10 of a voltage pattern, clipped at DB_FLOOR."""
    return np.maximum(20 * np.log10(np.abs(voltage) + 1e-12), DB_FLOOR)


def patterns(n_el, dx, element, steer_angle):
    """Normalized array factor, element pattern and total pattern.

    Args:
        n_el: Number of elements.
        dx: Element spacing [wavelengths].
        element: Callable mapping angles [deg] to the element voltage pattern.
        steer_angle: Commanded steer angle [deg].

    Returns:
        (theta [deg], AF, E_el, E) as voltage patterns.
    """
    L = (n_el - 1) * dx
    el_pos = np.linspace(-L / 2, L / 2, n_el)
    # Odd N_theta puts broadside (0 deg) exactly on the grid
    theta, af = ula.linear_antenna_gain(el_pos, N_theta=10001, steer_angle=steer_angle)
    af = af / n_el  # unit peak
    e_el = element(theta)
    return theta, af, e_el, af * e_el


def local_peak(theta, pattern, center, half_width=10):
    """Angle and dB level of the pattern maximum within center +/- half_width."""
    window = np.abs(theta - center) <= half_width
    i = np.argmax(np.abs(pattern[window]))
    return theta[window][i], to_db(pattern[window][i])


def plot_patterns(ax, theta, af, e_el, total, steer_angle):
    ax.plot(theta, to_db(af), "-", color="tab:blue", label=r"array factor $AF$")
    ax.plot(theta, to_db(e_el), "--", color="tab:orange", label=r"element $E_{el}$")
    ax.plot(theta, to_db(total), "-k", lw=1.5, label=r"total $E = AF \cdot E_{el}$")
    ax.axvline(steer_angle, color="gray", ls=":", label="steer angle")
    ax.set_title(rf"Steered to {steer_angle} deg")
    ax.set_xlabel(r"Angle $\theta$ [deg]")
    ax.set_ylabel("Normalized pattern [dB]")
    ax.set_xlim((-90, 90))
    ax.set_ylim((-40, 3))
    ax.grid()


def figure_legend(fig, axs):
    handles, labels = axs[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize="small")
    plt.tight_layout(rect=(0, 0.07, 1, 1))


def scan_figure(fig_num, n_el, dx, element, element_tex, element_txt, steer_angles):
    """Plot AF, element and total patterns at several steer angles; print peaks."""
    fig, axs = plt.subplots(1, len(steer_angles), figsize=(14, 4.5), sharey=True)
    fig.suptitle(
        rf"Total pattern = array factor $\times$ element pattern: {n_el} elements, "
        rf"$dx = \lambda/2$, element {element_tex}"
    )
    print(f"Figure {fig_num}: {n_el} elements, dx = lambda/2, element {element_txt}")
    print(
        "\tsteer [deg] | AF peak [deg] | total peak [deg] | pointing error [deg] | scan loss [dB]"
    )
    for ax, steer in zip(axs, steer_angles):
        theta, af, e_el, total = patterns(n_el, dx, element, steer)
        plot_patterns(ax, theta, af, e_el, total, steer)

        af_peak = theta[np.argmax(np.abs(af))]
        tot_peak, tot_db = local_peak(theta, total, steer)
        ax.plot(tot_peak, tot_db, "o", color="tab:red", label="total peak")
        print(
            f"\t{steer:11d} | {af_peak:13.2f} | {tot_peak:16.2f} | "
            f"{tot_peak - steer:20.2f} | {tot_db:14.2f}"
        )
    figure_legend(fig, axs)


## Shared array for the scan figures ########################################
# Filled aperture: the sinc element's width equals the lambda/2 spacing.
N_EL, DX = 8, 1 / 2
SCAN_ANGLES = [0, 30, 60]
sinc_element = partial(ula.uniform_element_pattern, width=DX)
cos_element = partial(ula.cosine_element_pattern, q=Q_COS)

## Figure 1: Sinc element — scan loss and beam pointing error ###############
scan_figure(
    1,
    N_EL,
    DX,
    sinc_element,
    r"$\mathrm{sinc}(w \sin\theta / \lambda)$, $w = \lambda/2$",
    "sinc(w sin(theta)), w = lambda/2",
    SCAN_ANGLES,
)


## Figure 2: Sinc element nulls hide grating lobes only at broadside ########
# Spacing (and element width) of one wavelength: the array factor has grating
# lobes wherever sin(theta) = sin(theta_0) + m, and the element has nulls at
# sin(theta) = m.  They coincide only for theta_0 = 0.
n_el, dx = 8, 1.0
steer_angles = [0, 20]
element = partial(ula.uniform_element_pattern, width=dx)

fig, axs = plt.subplots(1, len(steer_angles), figsize=(11, 4.5), sharey=True)
fig.suptitle(rf"Grating lobes vs sinc element pattern: {n_el} elements, $dx = w = \lambda$")
print(f"Figure 2: {n_el} elements, dx = w = lambda, element sinc(w sin(theta))")
print("\tsteer [deg] | grating lobe [deg] | mainlobe [dB] | grating lobe [dB]")
for ax, steer in zip(axs, steer_angles):
    theta, af, e_el, total = patterns(n_el, dx, element, steer)
    plot_patterns(ax, theta, af, e_el, total, steer)

    # m = -1 grating lobe of the array factor (lands at -90 deg for broadside)
    grating = np.rad2deg(np.arcsin(np.sin(np.deg2rad(steer)) - 1 / dx))
    ax.axvline(grating, color="tab:red", ls=":", label="AF grating lobe")
    _, main_db = local_peak(theta, total, steer)
    _, grating_db = local_peak(theta, total, grating)
    print(f"\t{steer:11d} | {grating:18.2f} | {main_db:13.2f} | {grating_db:17.2f}")

figure_legend(fig, axs)


## Figure 3: Cosine element — the same array with a realistic element #######
# Falls off faster than the lambda/2 sinc and nulls at endfire, so scan loss
# and pointing error are larger and, at 60 deg steer, the lobe near -90 deg
# drops from about -8 dB to about -16 dB.
scan_figure(
    3,
    N_EL,
    DX,
    cos_element,
    rf"$\cos^{{{Q_COS}}}\theta$",
    f"cos(theta)**{Q_COS}",
    SCAN_ANGLES,
)


## Figure 4: Scan loss and pointing error vs steer angle ####################
steer_sweep = np.arange(0, 61, 1)
models = [
    (r"sinc, $w = \lambda/2$", "sinc, w = lambda/2", sinc_element, "-"),
    (rf"$\cos^{{{Q_COS}}}\theta$", f"cos(theta)**{Q_COS}", cos_element, "--"),
]

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle(
    rf"Effect of the element pattern on a steered beam: {N_EL} elements, $dx = \lambda/2$"
)
print("Figure 4: at 60 deg steer")
for label, name, element, ls in models:
    peaks = []
    for steer in steer_sweep:
        theta, _, _, total = patterns(N_EL, DX, element, steer)
        peaks.append(local_peak(theta, total, steer, half_width=20))
    peaks = np.array(peaks)
    pointing_error, scan_loss = peaks[:, 0] - steer_sweep, peaks[:, 1]
    axs[0].plot(steer_sweep, scan_loss, ls, label=label)
    axs[1].plot(steer_sweep, pointing_error, ls, label=label)
    print(
        f"\t{name:20s}: scan loss = {scan_loss[-1]:6.2f} dB, "
        f"pointing error = {pointing_error[-1]:6.2f} deg"
    )

axs[0].set_ylabel("Scan loss: total peak [dB]")
axs[1].set_ylabel(r"Pointing error: $\theta_{peak} - \theta_0$ [deg]")
for ax in axs:
    ax.set_xlabel(r"Steer angle $\theta_0$ [deg]")
    ax.grid()
    ax.legend()
plt.tight_layout()

plt.show()
