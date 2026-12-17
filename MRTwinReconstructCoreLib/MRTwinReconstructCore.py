"""High-level reconstruction entry point for Siemens twix raw data.

:class:`MRTwinReconstructLogic` is the API used by the 3D Slicer extension
``MRTwixReconstruct`` (module ``MRTwinReconstruct``). It reads a Siemens
``.dat`` file, reconstructs it and returns SimpleITK images ready to be
loaded in Slicer.

Two pipelines are available:

* **Twix counters** (no ``sequencePath``): k-space positions come from the
  MDH counters (Col, Lin, Par) of the image data. Methods FFT, POCS, GRAPPA
  and CS on Cartesian scans; NUFFT and KWIC on Siemens radial scans, whose
  spoke angles are rebuilt from the spoke counter (golden angle in 2D, spiral
  phyllotaxis in 3D, see :mod:`.radial`).
* **Pulseq trajectory** (``sequencePath`` = the ``.seq`` file played on the
  scanner): every ADC sample of the ``.dat`` is placed with the k-space
  trajectory of the sequence, exactly as the sister package
  ``mrzero-reconstruct-core`` does for MRzero simulated signals. All methods,
  including the non-Cartesian NUFFT and KWIC and the inversion-recovery
  "Zero-filled" compressed sensing. Needs ``mrzero-reconstruct-core``
  (``pip install "mrtwin-reconstruct-core[pulseq]"``).
"""

from typing import Optional, Sequence

import SimpleITK as sitk
import torch

from . import nufft, reco_utils
from .compressed_sensing import reconstruct_cartesian_cs
from . import radial
from .RecoMRTwin import RecoMRTwin

#: Reconstruction methods accepted by ``runReconstruction`` (case-insensitive).
METHODS = ("FFT", "POCS", "GRAPPA", "CS", "NUFFT", "KWIC", "Zero-filled")

#: Methods that need the inversion timing of the Pulseq sequence.
SEQUENCE_ONLY_METHODS = ("Zero-filled",)

#: Non-Cartesian methods: with the .seq trajectory, or without it on a Siemens
#: radial scan (spoke angles from the spoke counter, see :mod:`.radial`).
RADIAL_METHODS = ("NUFFT", "KWIC")

#: NUFFT/KWIC matrix of the Pulseq pipeline when ``nufft_shape`` is None.
DEFAULT_SEQUENCE_NUFFT_SHAPE = (128, 128, 1)


def _import_mrzero():
    """``(load_sequence, RecoMRzero, image_direction)`` from mrzero-reconstruct-core."""
    try:
        from MRzeroReconstructCoreLib import MRzeroReconstructCore as mrzero_core
        from MRzeroReconstructCoreLib.RecoMRzero import RecoMRzero
    except ImportError as exc:
        raise ImportError(
            "Reconstruction with a Pulseq sequence needs mrzero-reconstruct-core: "
            "pip install \"mrtwin-reconstruct-core[pulseq]\" or "
            "pip install \"git+https://github.com/CyprienBouton/MRzeroReconstructCore.git\"."
        ) from exc
    direction = getattr(mrzero_core, "IMAGE_DIRECTION", reco_utils.IDENTITY_DIRECTION)
    return mrzero_core.load_sequence, RecoMRzero, direction


class MRTwinReconstructLogic:
    """Reconstruct Siemens twix raw data into SimpleITK volumes."""

    # ================================================================
    # HELPERS (kept as static methods for backward compatibility)
    # ================================================================

    @staticmethod
    def kspace_to_sitk(kspace: torch.Tensor) -> sitk.Image:
        """Multi-coil k-space -> log-compressed RSS display volume (unit spacing)."""
        return reco_utils.kspace_to_sitk(kspace, center_volume=False)

    @staticmethod
    def center_origin(sitk_img: sitk.Image) -> sitk.Image:
        """Put physical (0, 0, 0) at the centre of the volume."""
        return reco_utils.center_origin(sitk_img)

    @staticmethod
    def make_sitk_image(volume: torch.Tensor,
                        spacing: Sequence[float] = (1.0, 1.0, 1.0),
                        origin: Sequence[float] = (0.0, 0.0, 0.0),
                        direction: Sequence[float] = reco_utils.IDENTITY_DIRECTION,
                        center_volume: bool = False) -> sitk.Image:
        """Real ``[z, y, x]`` tensor -> float32 SimpleITK image."""
        return reco_utils.make_sitk_image(volume, spacing=spacing, origin=origin,
                                          direction=direction, center_volume=center_volume)

    # ================================================================
    # MAIN RECONSTRUCTION
    # ================================================================

    def runReconstruction(
        self,
        twixPath: str,
        method: str = "FFT",
        apply_centering: bool = True,
        pocs_iterations: int = 30,
        pocs_device: str = "cpu",
        pocs_dim: int = 0,
        kernelSize: Sequence[int] = (4, 1, 5),
        reg: float = 1e-4,
        af: Optional[Sequence[int]] = None,
        sequencePath: Optional[str] = None,
        reg_cs: float = 0.1,
        calib_kernel: str = "6:6:2",
        tol: float = 0.1,
        reference_scan: str = "mode",
        doRemoveNavigator: bool = True,
        nufft_shape: Optional[Sequence[int]] = None,
        nufft_fov: Optional[Sequence[float]] = None,
        kwic_shells: int = 10,
        kwic_shot_starts: Optional[Sequence[int]] = None,
        nufft_device: Optional[str] = None,
        spoke_order: str = "interleaved",
    ):
        """Reconstruct one twix file.

        Args:
            twixPath: Siemens ``.dat`` file.
            method: One of ``METHODS`` (case-insensitive). Zero-filled needs
                ``sequencePath``; NUFFT and KWIC need it unless the file is a
                Siemens radial scan.
            apply_centering: zero-pad k-space so that the scanner-reported
                centre is at index ``n // 2`` before the FFT (recommended for
                partial Fourier / asymmetric echo). Twix-counter pipeline only;
                the Pulseq pipeline always centres.
            pocs_iterations: POCS: number of iterations.
            pocs_device: POCS: torch device (``"cpu"`` or ``"cuda"``).
            pocs_dim: POCS: partial-Fourier axis (0 = Col / asymmetric echo,
                1 = Lin, 2 = Par).
            kernelSize: GRAPPA kernel ``(ky, kz, kx)``.
            reg: GRAPPA Tikhonov regularisation.
            af: GRAPPA acceleration ``(af_y, af_z)``; ``None`` = estimated
                from the sampling pattern.
            sequencePath: Pulseq ``.seq`` (or pickled MRzero sequence ``.pkl``)
                played on the scanner. When given, the ADC samples are placed
                with the sequence trajectory instead of the twix counters.
            reg_cs: CS and Zero-filled: L1-wavelet regularisation.
            calib_kernel: CS: widths ``"x:y:z"`` of the central window used to
                estimate the coil sensitivities.
            tol: Zero-filled: relative tolerance on the recovery duration.
            reference_scan: Zero-filled: reference duration, ``"mode"`` or
                ``"min"``.
            doRemoveNavigator: Pulseq pipeline: discard navigator blocks of
                inversion-recovery sequences (``RecoMRzero.remove_navigator``).
            nufft_shape: NUFFT/KWIC image dimensions (x, y, z). None: base
                resolution on every encoded axis for a radial twix (e.g.
                256 x 256 x 256 in 3D), ``(128, 128, 1)`` with a sequence.
            nufft_fov: NUFFT/KWIC field of view (x, y, z) in metres. None:
                readout FOV of the header for a radial twix; estimated from
                uniform radial readout spacing with a sequence.
            kwic_shells: KWIC: number of equal-width radial shells.
            kwic_shot_starts: KWIC with a sequence: zero-based sequence
                repetition indices starting shots. Defaults to detecting
                near-180-degree pulses. Without a sequence the shots are the
                ``Seg`` counter of the twix.
            nufft_device: device for NUFFT and KWIC, ``"cuda"`` (cuFINUFFT)
                or ``"cpu"`` (FINUFFT). None uses the GPU when PyTorch sees
                one and cuFINUFFT is installed, else the CPU.
            spoke_order: 3D radial twix without a sequence: how spokes map
                onto the spiral phyllotaxis, ``"sequential"`` (spoke n = Lin)
                or ``"interleaved"`` (default, Piccini: each shot sweeps the sphere), see
                :mod:`.radial`.

        Returns:
            ``(image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk)``:
            the magnitude image (RSS over coils), the k-space used for that
            image and the raw k-space, both as log-magnitude display volumes.
            Twix-counter pipeline: unit spacing, Lin axis flipped. Pulseq
            pipeline: same geometry as ``mrzero-reconstruct-core`` (spacing in
            mm from the k-space step, centred on the origin, MRzero image
            direction), so a scan and its MRzero simulation overlay.
        """
        method_key = method.strip().upper()
        if method_key not in {m.upper() for m in METHODS}:
            raise ValueError(
                f"Unknown reconstruction method: {method}. "
                f"Available methods: {', '.join(METHODS)}."
            )

        reco = RecoMRTwin(twixPath)

        if sequencePath is not None:
            return self._reconstruct_with_sequence(
                reco, sequencePath, method_key,
                pocs_iterations=pocs_iterations, pocs_device=pocs_device, pocs_dim=pocs_dim,
                kernelSize=kernelSize, reg=reg, af=af, reg_cs=reg_cs,
                calib_kernel=calib_kernel, tol=tol, reference_scan=reference_scan,
                doRemoveNavigator=doRemoveNavigator,
                nufft_shape=DEFAULT_SEQUENCE_NUFFT_SHAPE if nufft_shape is None else nufft_shape,
                nufft_fov=nufft_fov, kwic_shells=kwic_shells,
                kwic_shot_starts=kwic_shot_starts, nufft_device=nufft_device,
            )

        if method_key in RADIAL_METHODS:
            if not radial.is_radial(reco.twixobj):
                raise ValueError(
                    f"Method {method} needs a Siemens radial scan or the Pulseq sequence "
                    "played on the scanner (sequencePath): this twix file is not radial."
                )
            return self._reconstruct_radial(
                reco, kwic_shells=kwic_shells if method_key == "KWIC" else None,
                nufft_shape=nufft_shape, nufft_fov=nufft_fov,
                nufft_device=nufft_device, spoke_order=spoke_order,
            )

        if method_key in {m.upper() for m in SEQUENCE_ONLY_METHODS}:
            raise ValueError(
                f"Method {method} needs the Pulseq sequence played on the scanner "
                "(sequencePath) for its inversion timing."
            )

        raw_kspace = reco.get_kspace(apply_centering=False)
        raw_kspace_sitk = self.kspace_to_sitk(raw_kspace)

        if apply_centering:
            reconstruction_kspace, reco.kspace_center = reco.center_kspace(raw_kspace)
        else:
            reconstruction_kspace = raw_kspace.clone()
            reco.kspace_center = reco.twix_center

        # ------------------------------------------------------------
        # Reconstruction
        # ------------------------------------------------------------
        if method_key == "POCS":
            reconstruction_kspace = reco.pocs_partial_fourier(
                reconstruction_kspace,
                dim_enc=(0, 1, 2),
                dim_pf=pocs_dim,
                number_of_iterations=pocs_iterations,
                center_index=int(reco.kspace_center[pocs_dim]),
                device=pocs_device,
            )

        elif method_key == "GRAPPA":
            refscan = reco.get_refscan_kspace(raw_kspace.shape)
            if refscan is None:
                acs_source = reconstruction_kspace          # integrated ACS lines
            elif apply_centering:
                acs_source, _ = reco.center_kspace(refscan)  # same padding as the image
            else:
                acs_source = refscan
            acs = reco.get_acs_from_kspace(acs_source, reco.kspace_center)
            reconstruction_kspace = reco.grappa_reconstruct(
                reconstruction_kspace, acs, af=af, kernel_size=kernelSize, reg=reg
            )

        if method_key == "CS":
            output = reco.cs_reconstruct(reconstruction_kspace, regularization=reg_cs,
                                         calib_kernel=calib_kernel)
            # K-space consistent with the coil-combined CS image.
            reconstruction_kspace = reco_utils.centered_fft(output)
        else:
            output = reco.fft_reconstruct(reconstruction_kspace)

        # ------------------------------------------------------------
        # Coil combination and conversion
        # ------------------------------------------------------------
        magnitude = reco_utils.rss(output, dim=-1) if output.dim() == 4 else output.abs()
        volume = torch.flip(magnitude.permute(2, 1, 0), dims=(1,))
        image_sitk = self.make_sitk_image(volume, spacing=reco.get_spacing(magnitude.shape))
        reconstruction_kspace_sitk = self.kspace_to_sitk(reconstruction_kspace)

        return image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk

    # ================================================================
    # RADIAL TWIX PIPELINE (no sequence)
    # ================================================================

    def _reconstruct_radial(self, reco_twix: RecoMRTwin, kwic_shells, nufft_shape,
                            nufft_fov, nufft_device, spoke_order):
        """NUFFT (``kwic_shells`` None) or KWIC of a Siemens radial twix file.

        Spoke angles come from the spoke counter (:mod:`.radial`). The image
        is centred on the origin with the voxel size FOV / matrix; the
        second and third volumes are both the Cartesian spectrum of the
        coil images, since radial samples have no Cartesian raw volume.
        """
        readouts = radial.read_radial(reco_twix.twixobj)
        output, spacing = radial.radial_reconstruct(
            readouts, shape=nufft_shape, fov=nufft_fov, spoke_order=spoke_order,
            kwic_shells=kwic_shells, device=nufft_device,
        )
        magnitude = reco_utils.rss(output, dim=-1)
        image_sitk = self.make_sitk_image(magnitude.permute(2, 1, 0), spacing=spacing,
                                          center_volume=True)
        kspace_sitk = reco_utils.kspace_to_sitk(reco_utils.centered_fft(output),
                                                center_volume=True)
        return image_sitk, kspace_sitk, kspace_sitk

    # ================================================================
    # PULSEQ PIPELINE
    # ================================================================

    def _reconstruct_with_sequence(self, reco_twix: RecoMRTwin, sequencePath: str,
                                   method_key: str, **opts):
        """Reconstruct the ADC stream of a twix file with the trajectory of its ``.seq``.

        The measured ADC stream ``[n_samples, ncoils]`` replaces the MRzero
        simulated signal in the ``mrzero-reconstruct-core`` pipeline: Cartesian
        gridding from ``seq.get_kspace()`` (FFT, POCS, GRAPPA, CS, Zero-filled)
        or density-compensated NUFFT on the exact coordinates (NUFFT, KWIC).
        """
        load_sequence, RecoMRzero, image_direction = _import_mrzero()

        signal = reco_twix.get_adc_signal()
        reco = RecoMRzero(load_sequence(sequencePath))
        if opts["doRemoveNavigator"]:
            reco.remove_navigator()

        if method_key in {"NUFFT", "KWIC"}:
            signal = signal.to(nufft.resolve_device(opts["nufft_device"]))
            if method_key == "KWIC":
                output = reco.kwic_reconstruct(signal, opts["nufft_shape"], opts["nufft_fov"],
                                               opts["kwic_shells"], opts["kwic_shot_starts"])
            else:
                output = reco.nufft_reconstruct(signal, opts["nufft_shape"], opts["nufft_fov"])
            output = output.cpu()
            reconstruction_kspace = reco_utils.centered_fft(output)
            # Nonuniform samples have no Cartesian raw volume: show the
            # reconstructed Cartesian spectrum as the third volume instead.
            raw_kspace_sitk = reco_utils.kspace_to_sitk(reconstruction_kspace, center_volume=True)
        else:
            raw_kspace, _, _, _ = reco.cartesian_kspace_grid(signal)
            raw_kspace_sitk = reco_utils.kspace_to_sitk(raw_kspace, center_volume=True)

            if method_key == "ZERO-FILLED":
                output = reco.zero_filled_cs(raw_kspace, tolerance=opts["tol"],
                                             regularization=opts["reg_cs"],
                                             reference_scan=opts["reference_scan"])
                reconstruction_kspace = reco_utils.centered_fft(output)
            else:
                kspace, center = reco.center_kspace(raw_kspace)
                if method_key == "POCS":
                    kspace = reco_utils.pocs_partial_fourier(
                        kspace, dim_enc=(0, 1, 2), dim_pf=opts["pocs_dim"],
                        number_of_iterations=opts["pocs_iterations"],
                        center_index=int(center[opts["pocs_dim"]]),
                        device=opts["pocs_device"],
                    )
                elif method_key == "GRAPPA":
                    acs = reco.get_acs_from_kspace(kspace, center)
                    kspace = reco.grappa_reconstruct(kspace, acs, af=opts["af"],
                                                     kernel_size=opts["kernelSize"],
                                                     reg=opts["reg"])
                if method_key == "CS":
                    acquired = (kspace != 0).any(dim=-1)
                    output = reconstruct_cartesian_cs(kspace, acquired, acquired,
                                                      opts["reg_cs"], opts["calib_kernel"])
                    reconstruction_kspace = reco_utils.centered_fft(output)
                else:
                    reconstruction_kspace = kspace
                    output = reco.fft_reconstruct(kspace)

        magnitude = reco_utils.rss(output, dim=-1) if output.dim() == 4 else output.abs()
        image_sitk = self.make_sitk_image(
            magnitude.permute(2, 1, 0),
            spacing=reco.get_spacing(magnitude.shape),
            direction=image_direction,
            center_volume=True,
        )
        reconstruction_kspace_sitk = reco_utils.kspace_to_sitk(reconstruction_kspace,
                                                               center_volume=True)
        return image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk

    # ================================================================
    # MULTIPLE-FILE RECONSTRUCTION
    # ================================================================

    def runMultipleReconstructions(self, twixPaths, method="FFT", **kwargs):
        """Run :meth:`runReconstruction` on several files.

        Extra keyword arguments (e.g. ``sequencePath``) are forwarded to
        :meth:`runReconstruction`. Errors are caught per file.

        Returns:
            list of ``{"filename", "result", "error"}`` dicts, where ``result``
            is the tuple returned by :meth:`runReconstruction` (or None) and
            ``error`` the error message (or None).
        """
        results = []
        for twixPath in twixPaths:
            try:
                result = self.runReconstruction(twixPath, method, **kwargs)
                results.append({"filename": twixPath, "result": result, "error": None})
            except Exception as exc:  # keep going with the other files
                results.append({"filename": twixPath, "result": None, "error": str(exc)})
        return results
