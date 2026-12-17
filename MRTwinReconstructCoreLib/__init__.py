"""MRTwin reconstruction core (Siemens twix raw data).

Reconstructs Siemens ``.dat`` raw data (FFT, POCS partial Fourier, GRAPPA,
wavelet-regularized compressed sensing; NUFFT and KWIC of Siemens radial
scans; with the Pulseq ``.seq`` also NUFFT, KWIC and inversion-recovery
"Zero-filled" CS) into SimpleITK volumes. Used by
the 3D Slicer extension ``MRTwixReconstruct``.

Public API::

    from MRTwinReconstructCoreLib import MRTwinReconstructLogic
    image, kspace, raw_kspace = MRTwinReconstructLogic().runReconstruction(
        "meas.dat", "FFT")
    image, kspace, raw_kspace = MRTwinReconstructLogic().runReconstruction(
        "meas.dat", "KWIC", sequencePath="sequence.seq")
"""

__version__ = "0.4.0"

from .MRTwinReconstructCore import (METHODS, RADIAL_METHODS, SEQUENCE_ONLY_METHODS,
                                    MRTwinReconstructLogic)
from .RecoMRTwin import RecoMRTwin

__all__ = ["MRTwinReconstructLogic", "RecoMRTwin", "METHODS", "RADIAL_METHODS", "SEQUENCE_ONLY_METHODS",
           "__version__"]
