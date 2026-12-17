"""End-to-end tests of MRTwinReconstructLogic with a fake twix reader.

No ``.dat`` file is needed: :class:`FakeRecoMRTwin` serves a synthetic
phantom with the same array layout as twixtools ([Par, Lin, Cha, Col]).
"""

import SimpleITK as sitk
import torch

from MRTwinReconstructCoreLib import MRTwinReconstructCore as core
from MRTwinReconstructCoreLib import MRTwinReconstructLogic, RecoMRTwin, reco_utils
from phantom import make_phantom, relative_error

FAKE_FILES = {}


class FakeMdb:
    """Stand-in for a twixtools measurement data block: one readout ``[Cha, Col]``."""

    def __init__(self, data, flags=()):
        self.data = data
        self.flags = set(flags)

    def is_flag_set(self, flag):
        return flag in self.flags


def _readouts(kspace):
    """One MDB per (Lin, Par) line in Par-outer, Lin-inner order, then an ACQEND block."""
    nx, ny, nz, _ = kspace.shape
    mdbs = [FakeMdb(kspace[:, y, z].T.numpy()) for z in range(nz) for y in range(ny)
            if kspace[:, y, z].abs().sum() > 0]
    return mdbs + [FakeMdb(kspace[:16, 0, 0].T.numpy() * 0 + 1, flags=("ACQEND",))]


class FakeRecoMRTwin(RecoMRTwin):
    def __init__(self, filename):
        kspace = FAKE_FILES[filename]                       # [Col, Lin, Par, Cha]
        twix = kspace.numpy().transpose(2, 1, 3, 0)         # [Par, Lin, Cha, Col]
        self.filename = filename
        self.twixobj = {"mdb": _readouts(kspace)}
        self.twixmap = {"image": twix}
        self.image_data = twix
        self.twix_center = tuple(n // 2 for n in kspace.shape[:3])
        self.kspace_center = self.twix_center


def _run(kspace, method, **kwargs):
    FAKE_FILES["fake.dat"] = kspace
    original = core.RecoMRTwin
    core.RecoMRTwin = FakeRecoMRTwin
    try:
        return MRTwinReconstructLogic().runReconstruction("fake.dat", method, **kwargs)
    finally:
        core.RecoMRTwin = original


def _expected_image(images):
    volume = torch.flip(reco_utils.rss(images).permute(2, 1, 0), dims=(1,))
    return volume.numpy()


def _image_error(image_sitk, images):
    array = torch.from_numpy(sitk.GetArrayFromImage(image_sitk))
    return relative_error(array, torch.from_numpy(_expected_image(images)))


def test_fft():
    images, kspace = make_phantom()
    image, recon_kspace, raw_kspace = _run(kspace, "fft")
    assert image.GetSize() == (32, 32, 4)
    assert raw_kspace.GetSize() == (32, 32, 4)
    assert _image_error(image, images) < 1e-5


def test_pocs_partial_fourier_on_lin():
    images, kspace = make_phantom()
    partial = kspace.clone()
    partial[:, :10] = 0
    zero_filled, *_ = _run(partial, "FFT")
    pocs, *_ = _run(partial, "POCS", pocs_dim=1, pocs_iterations=20)
    assert _image_error(pocs, images) < _image_error(zero_filled, images)


def test_grappa_integrated_acs():
    images, kspace = make_phantom()
    undersampled = kspace.clone()
    undersampled[:, 1::2] = 0
    undersampled[:, 10:22] = kspace[:, 10:22]
    image, *_ = _run(undersampled, "GRAPPA", kernelSize=(4, 1, 5))
    assert _image_error(image, images) < 0.1


def test_unknown_method():
    _, kspace = make_phantom()
    try:
        _run(kspace, "SENSE")
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def _scaled_error(image_sitk, target):
    """Relative error after the least-squares scaling of the image onto ``target``.

    CS works on data normalised to a maximum of one, so its image has an
    arbitrary global scale.
    """
    array = torch.from_numpy(sitk.GetArrayFromImage(image_sitk)).double()
    target = torch.as_tensor(target).double()
    array *= (array * target).sum() / array.square().sum()
    return float((array - target).norm() / target.norm())


def test_cs_beats_zero_filling_on_undersampled_lines():
    images, kspace = make_phantom()
    undersampled = kspace.clone()
    undersampled[:, 1::2] = 0
    undersampled[:, 12:20] = kspace[:, 12:20]
    target = _expected_image(images)
    zero_filled, *_ = _run(undersampled, "FFT")
    cs, recon_kspace, _ = _run(undersampled, "cs", reg_cs=1e-3)
    assert cs.GetSize() == recon_kspace.GetSize() == (32, 32, 4)
    assert _scaled_error(cs, target) < _scaled_error(zero_filled, target)


def test_adc_signal_concatenates_readouts_and_skips_scanner_blocks():
    _, kspace = make_phantom()
    FAKE_FILES["fake.dat"] = kspace
    signal = FakeRecoMRTwin("fake.dat").get_adc_signal()
    expected = kspace.permute(2, 1, 0, 3).reshape(-1, kspace.shape[-1])   # Par, Lin, Col order
    assert signal.shape == expected.shape
    assert torch.equal(signal, expected)


def test_sequence_only_methods_need_a_sequence():
    import pytest
    _, kspace = make_phantom()
    with pytest.raises(ValueError, match="sequencePath"):
        _run(kspace, "Zero-filled")


def test_radial_methods_on_cartesian_twix_need_a_sequence():
    import pytest
    _, kspace = make_phantom()
    for method in ("NUFFT", "KWIC"):
        with pytest.raises(ValueError, match="not radial"):
            _run(kspace, method)


# ---------------------------------------------------------------------
# Pulseq pipeline (needs mrzero-reconstruct-core)
# ---------------------------------------------------------------------

DK = 1 / 0.2  # k-space step [1/m] -> 200 mm field of view


class FakeSequence(list):
    """Minimal stand-in for MRzeroCore.Sequence: only get_kspace() is used."""

    def __init__(self, kspace_coords):
        super().__init__()
        self._coords = kspace_coords

    def get_kspace(self):
        return self._coords


def _readout_order_coords(shape=(32, 32, 4)):
    """Trajectory [n, 4] in 1/m matching the ADC order of _readouts (Par, Lin, Col)."""
    nx, ny, nz = shape
    iz, iy, ix = torch.meshgrid(torch.arange(nz), torch.arange(ny), torch.arange(nx),
                                indexing="ij")
    coords = torch.stack([(ix - nx // 2) * DK, (iy - ny // 2) * DK, (iz - nz // 2) * DK,
                          torch.zeros_like(ix)], dim=-1)
    return coords.reshape(-1, 4).float()


def _patch_sequence(monkeypatch, coords):
    import pytest
    mrzero_core = pytest.importorskip("MRzeroReconstructCoreLib.MRzeroReconstructCore")
    monkeypatch.setattr(mrzero_core, "load_sequence", lambda _: FakeSequence(coords))


def test_fft_with_sequence_grids_adc_stream_like_mrzero(monkeypatch):
    images, kspace = make_phantom()
    _patch_sequence(monkeypatch, _readout_order_coords())
    image, *_ = _run(kspace, "FFT", sequencePath="fake.seq", doRemoveNavigator=False)
    array = torch.from_numpy(sitk.GetArrayFromImage(image))
    assert relative_error(array, reco_utils.rss(images).permute(2, 1, 0)) < 1e-5
    assert all(abs(s - e) < 1e-3 for s, e in zip(image.GetSpacing(), (6.25, 6.25, 50.0)))


def test_grappa_and_cs_with_sequence(monkeypatch):
    images, kspace = make_phantom()
    undersampled = kspace.clone()
    undersampled[:, 1::2] = 0
    undersampled[:, 10:22] = kspace[:, 10:22]
    coords = _readout_order_coords()
    # The ADC stream only holds the acquired lines; keep their coordinates.
    lines = undersampled.abs().sum(dim=(0, 3)).T.reshape(-1) > 0       # [Par * Lin]
    coords = coords.reshape(-1, 32, 4)[lines].reshape(-1, 4)
    _patch_sequence(monkeypatch, coords)
    target = reco_utils.rss(images).permute(2, 1, 0)
    grappa, *_ = _run(undersampled, "GRAPPA", sequencePath="fake.seq", doRemoveNavigator=False,
                      kernelSize=(4, 1, 5))
    cs, *_ = _run(undersampled, "CS", sequencePath="fake.seq", doRemoveNavigator=False,
                  reg_cs=1e-3)
    assert _scaled_error(grappa, target) < 0.1
    assert _scaled_error(cs, target) < 0.3


def test_radial_nufft_with_sequence(monkeypatch):
    from MRTwinReconstructCoreLib import nufft

    angles = torch.arange(48) * torch.pi / 48
    radii = torch.linspace(-0.49, 0.49, 48)
    trajectory = torch.stack((torch.cos(angles)[:, None] * radii,
                              torch.sin(angles)[:, None] * radii)).reshape(2, -1)
    shape, fov = (32, 32, 1), (0.2, 0.2, 0.005)
    coords = torch.zeros(trajectory.shape[1], 4)
    coords[:, :2] = trajectory.T * 32 / 0.2
    phantom_image = torch.zeros(1, 1, 32, 32, dtype=torch.complex64)
    phantom_image[:, :, 12:20, 12:20] = 1
    samples = nufft.forward(phantom_image, 2 * torch.pi * trajectory)[0].cpu()   # [Cha, n]
    _patch_sequence(monkeypatch, coords)

    # One readout (spoke) of 48 samples per MDB, as the scanner stores them.
    class RadialReco(FakeRecoMRTwin):
        def __init__(self, filename):
            self.filename = filename
            self.twixobj = {"mdb": [FakeMdb(spoke.numpy()) for spoke in samples.split(48, dim=1)]}
            self.twixmap = {}

    original = core.RecoMRTwin
    core.RecoMRTwin = RadialReco
    try:
        volumes = MRTwinReconstructLogic().runReconstruction(
            "radial.dat", "NUFFT", sequencePath="radial.seq", doRemoveNavigator=False,
            nufft_shape=shape, nufft_fov=fov)
    finally:
        core.RecoMRTwin = original
    reconstructed = torch.tensor(sitk.GetArrayFromImage(volumes[0])[0])
    target = phantom_image[0, 0].abs().T
    reconstructed *= (target * reconstructed).sum() / reconstructed.square().sum()
    assert (target - reconstructed).norm() / target.norm() < 0.2
    assert all(v.GetSize() == shape for v in volumes)
    assert volumes[0].GetSpacing() == (6.25, 6.25, 5.0)
