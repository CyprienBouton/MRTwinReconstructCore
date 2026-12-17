"""Radial reconstruction of twix data without a Pulseq sequence.

Synthetic radial twix measurements are simulated with a forward NUFFT along
the same spoke directions as :mod:`MRTwinReconstructCoreLib.radial`, so these
tests check the k-space scaling, density compensation, KWIC selection and
pipeline wiring; whether a given scanner sequence really uses these spoke
angles can only be checked on its own data.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from MRTwinReconstructCoreLib import MRTwinReconstructCore as core
from MRTwinReconstructCoreLib import MRTwinReconstructLogic, RecoMRTwin, nufft, radial


class FakeRadialMdb:
    """Stand-in for a twixtools imaging readout ``[Cha, Col]`` with its MDH."""

    def __init__(self, data, lin, seg, center_col):
        self.data = data
        counters = dict(Lin=lin, Seg=seg, Par=0, Sli=0, Eco=0, Rep=0, Phs=0, Set=0, Ave=0)
        self.mdh = SimpleNamespace(Counter=SimpleNamespace(**counters), CenterCol=center_col)

    def is_image_scan(self):
        return True

    def is_flag_set(self, flag):
        return False


def _phantom(n, ndim):
    """Off-centre ellipsoid plus a brighter cube, ``[n, n, n]`` (3D) or ``[n, n, 1]`` (2D)."""
    axes = np.meshgrid(*[np.linspace(-1, 1, n)] * ndim, indexing="ij")
    image = ((axes[0] - 0.1) ** 2 / 0.6 ** 2 + sum(a ** 2 / 0.5 ** 2 for a in axes[1:]) < 1) * 1.0
    cube = np.all([np.abs(a + 0.3) < 0.15 for a in axes], axis=0)
    image = image + cube
    return image.reshape(n, n, n if ndim == 3 else 1)


def _radial_twix(phantom, ndim, n_shots, spokes_per_shot, spoke_order, ncoils=2):
    """Twix-like dict of radial spokes sampling ``phantom`` (base resolution n, 2x oversampling)."""
    n = phantom.shape[0]
    ncol = 2 * n
    n_spokes = n_shots * spokes_per_shot
    lin = np.arange(n_spokes)
    seg = lin // spokes_per_shot
    readouts = radial.RadialReadouts(
        data=np.zeros((n_spokes, ncoils, ncol), np.complex64), spoke=lin, shot=seg,
        center_col=n, ndim=ndim, base_resolution=n, oversampling=2.0,
        fov_mm=(200.0, 200.0, 200.0))
    directions = radial.spoke_directions(readouts, spoke_order)[:, :ndim]
    radius = np.arange(ncol) - n
    omega = (directions[:, None, :] * radius[None, :, None] * np.pi / n).reshape(-1, ndim)

    coils = np.stack([np.ones_like(phantom), np.linspace(0.5, 1.5, n).reshape(-1, 1, 1)
                      * np.ones_like(phantom)])[:ncoils]
    images = torch.as_tensor((coils * phantom).reshape(ncoils, *phantom.shape[:ndim]),
                             dtype=torch.complex64)[None]
    samples = nufft.forward(images, torch.as_tensor(omega.T.copy(), dtype=torch.float32))[0]
    data = samples.cpu().numpy().reshape(ncoils, n_spokes, ncol).transpose(1, 0, 2)

    mdbs = [FakeRadialMdb(data[i], int(lin[i]), int(seg[i]), n) for i in range(n_spokes)]
    sli = {"dReadoutFOV": 200.0, "dPhaseFOV": 200.0, "dThickness": 200.0 if ndim == 3 else 5.0}
    header = {"MeasYaps": {"sKSpace": {"ucTrajectory": 2, "ucDimension": 4 if ndim == 3 else 2,
                                       "lBaseResolution": n},
                           "sSliceArray": {"asSlice": [sli]}},
              "Dicom": {"flReadoutOSFactor": 2.0}}
    return {"hdr": header, "mdb": mdbs}


FAKE_TWIX = {}


class FakeRadialReco(RecoMRTwin):
    def __init__(self, filename):
        self.filename = filename
        self.twixobj = FAKE_TWIX[filename]


def _run(twix, method, **kwargs):
    FAKE_TWIX["radial.dat"] = twix
    original = core.RecoMRTwin
    core.RecoMRTwin = FakeRadialReco
    try:
        return MRTwinReconstructLogic().runReconstruction("radial.dat", method, **kwargs)
    finally:
        core.RecoMRTwin = original


def _correlation(image_sitk, phantom):
    """Pearson correlation of the reconstructed magnitude with the phantom magnitude."""
    array = sitk.GetArrayFromImage(image_sitk).transpose(2, 1, 0).ravel()   # back to [x, y, z]
    return float(np.corrcoef(array, phantom.ravel())[0, 1])


def test_interleaved_order_puts_a_navigator_first_and_sweeps_every_shot():
    shot = np.repeat(np.arange(5), 7)
    n, total, navigator = radial.phyllotaxis_index(np.arange(35), shot, "interleaved")
    assert np.array_equal(navigator, np.tile([True] + [False] * 6, 5))
    assert total == 30 and sorted(n[~navigator]) == list(range(1, 31))
    assert np.array_equal(n[(shot == 0) & ~navigator], np.arange(6) * 5 + 1)
    with pytest.raises(ValueError):
        radial.phyllotaxis_index(np.arange(35), shot, "random")


def test_phyllotaxis_directions_cover_the_sphere():
    readouts = SimpleNamespace(ndim=3, spoke=np.arange(1000), shot=np.zeros(1000, int))
    directions = radial.spoke_directions(readouts, "sequential")
    assert np.allclose(np.linalg.norm(directions, axis=1), 1)
    assert directions[0, 2] == pytest.approx(1) and directions[-1, 2] < -0.99   # north to south pole
    assert abs(directions[:, 0].mean()) < 0.05 and abs(directions[:, 1].mean()) < 0.05


def test_nufft_2d_golden_angle():
    phantom = _phantom(32, 2)
    twix = _radial_twix(phantom, 2, n_shots=4, spokes_per_shot=25, spoke_order="sequential")
    image, kspace, _ = _run(twix, "NUFFT")
    assert image.GetSize() == (32, 32, 1)
    assert image.GetSpacing()[:2] == pytest.approx((200 / 32, 200 / 32))
    assert _correlation(image, phantom) > 0.9


@pytest.mark.parametrize("spoke_order", ["sequential", "interleaved"])
def test_nufft_and_kwic_3d_phyllotaxis(spoke_order):
    phantom = _phantom(16, 3)
    twix = _radial_twix(phantom, 3, n_shots=20, spokes_per_shot=31, spoke_order=spoke_order)
    nufft, *_ = _run(twix, "NUFFT", spoke_order=spoke_order)
    assert nufft.GetSize() == (16, 16, 16)
    assert _correlation(nufft, phantom) > 0.85
    # KWIC keeps 2 s + 1 spokes per shot in shell s (9 of 31 at the edge here), so
    # outer k-space is undersampled and the image is less faithful than NUFFT.
    kwic, *_ = _run(twix, "KWIC", spoke_order=spoke_order, kwic_shells=4)
    assert _correlation(kwic, phantom) > 0.4


def test_wrong_spoke_order_degrades_the_image():
    phantom = _phantom(16, 3)
    twix = _radial_twix(phantom, 3, n_shots=20, spokes_per_shot=31, spoke_order="interleaved")
    right, *_ = _run(twix, "NUFFT", spoke_order="interleaved")
    wrong, *_ = _run(twix, "NUFFT", spoke_order="sequential")
    # Both orders use the same directions, only assigned to other spokes; the
    # common k = 0 keeps the coarse image, so the loss is moderate at 16^3.
    assert _correlation(wrong, phantom) < _correlation(right, phantom) - 0.1


def test_smaller_matrix_keeps_the_fov():
    phantom = _phantom(32, 2)
    twix = _radial_twix(phantom, 2, n_shots=4, spokes_per_shot=25, spoke_order="sequential")
    image, *_ = _run(twix, "NUFFT", nufft_shape=(16, 16, 1))
    assert image.GetSize() == (16, 16, 1)
    assert image.GetSpacing()[:2] == pytest.approx((200 / 16, 200 / 16))


def test_shape_must_match_scan_dimension():
    phantom = _phantom(16, 3)
    twix = _radial_twix(phantom, 3, n_shots=4, spokes_per_shot=10, spoke_order="sequential")
    with pytest.raises(ValueError, match="3D"):
        _run(twix, "NUFFT", nufft_shape=(16, 16, 1))


def test_kwic_mask_keeps_2s_plus_1_spokes_per_shot_in_shell_s():
    readouts = SimpleNamespace(shot=np.repeat(np.arange(3), 9),
                               data=np.zeros((27, 1, 8)), center_col=4)
    keep = radial.kwic_spoke_mask(readouts, shells=4)
    radius = np.abs(np.arange(8) - 4)                       # 4 3 2 1 0 1 2 3
    shell = np.clip(np.ceil(radius / 4 * 4), 1, 4)
    for col in range(8):
        kept = keep[:9, col]
        assert kept.sum() == min(2 * shell[col] + 1, 9)
        assert kept[4]                                      # the middle spoke of the shot


def test_inversion_signs_follow_the_k0_phase_along_the_shot():
    n_shots, length = 6, 10
    sign = np.where(np.arange(length) < 4, -1.0, 1.0)                # null between readouts 3 and 4
    phase = np.exp(1j * np.random.default_rng(1).uniform(0, 2 * np.pi, (1, 3, 1)))   # per-coil phase
    data = (np.tile(sign, n_shots)[:, None, None] * phase * np.ones((1, 1, 16))).astype(np.complex64)
    readouts = SimpleNamespace(data=data, shot=np.repeat(np.arange(n_shots), length), center_col=8)
    assert np.array_equal(radial.inversion_signs(readouts, center_halfwidth=2), np.tile(sign, n_shots))


def test_samples_are_kept_inside_the_inscribed_sphere_for_every_direction():
    """Axis-aligned and diagonal spokes keep the same samples: no cube corners."""
    from unittest import mock
    n = 16
    directions = np.array([[1, 0, 0], [0, 0, 1], np.ones(3) / np.sqrt(3)])
    readouts = radial.RadialReadouts(
        data=np.ones((3, 1, 2 * n * 2), np.complex64), spoke=np.arange(3), shot=np.zeros(3, int),
        center_col=2 * n, ndim=3, base_resolution=2 * n, oversampling=2.0,
        fov_mm=(200.0, 200.0, 200.0))
    captured = {}

    class SpyOperator:
        def __init__(self, omega, shape, device=None):
            captured["omega"] = torch.as_tensor(omega)
            self.shape, self.device = shape, torch.device("cpu")

        def adjoint(self, samples):
            return torch.zeros(self.shape, dtype=torch.complex64)

    with mock.patch.object(radial, "spoke_directions", lambda *a, **k: directions), \
            mock.patch.object(radial, "phyllotaxis_index", lambda *a, **k: (None, None, np.zeros(3, bool))), \
            mock.patch.object(radial.nufft, "NufftOperator", SpyOperator):
        radial.radial_reconstruct(readouts, shape=(n, n, n))
    radius = captured["omega"].norm(dim=0)
    assert radius.max() < np.pi
    assert len(radius) == 3 * (2 * n - 1)             # |c| < n on each spoke, whatever its direction
