"""The exceptions this package raises.

Every one says which stage of the pipeline it came from and why, as attributes, so that a
caller can act on a failure without parsing its message. The message itself says what to
change about the photos.

The classes live here rather than in the native module because the Rust side constructs
them by importing this module, and because two base classes is a plain class statement in
Python.
"""

__all__ = [
    "PixelmapMultiviewError",
    "InvalidInputError",
    "ReconstructionError",
    "CancelledError",
    "GpuError",
]


class PixelmapMultiviewError(Exception):
    """Base class for every error raised by :mod:`pixelmap_multiview`.

    Attributes:
        stage: The stage that failed, one of the names in :data:`STAGES`, such as
            ``"registration"``.
        reason: Which failure it was, in snake_case, such as ``"too_few_tracks"`` or
            ``"bundle_adjustment"``. Stable across releases for the failures that exist
            today; match on this rather than on the message.

    Any further keyword arguments are the failure's own details, set as attributes of the
    same name — ``found`` and ``minimum`` for too few photos, ``median_px`` for a bundle
    adjustment that did not converge, and so on. :attr:`details` holds them all.
    """

    def __init__(self, message, stage=None, reason=None, **details):
        super().__init__(message)
        self.stage = stage
        self.reason = reason
        self.details = details
        for name, value in details.items():
            setattr(self, name, value)


class InvalidInputError(PixelmapMultiviewError, ValueError):
    """The photos or settings could not be used at all.

    Too few photos, photos of different sizes, a photo smaller than
    :data:`MIN_DIMENSION`, or an impossible focal length. Also a ``ValueError``, since
    that is what it means.
    """


class ReconstructionError(PixelmapMultiviewError):
    """The photos were valid, but no trustworthy model could be built from them.

    The pipeline fails loudly rather than returning a plausible-looking wrong model. The
    message says what to do differently: take the photos closer together, step sideways
    rather than turning on the spot, include things at different distances.
    """


class CancelledError(PixelmapMultiviewError):
    """The run was stopped by :meth:`Job.cancel`. :attr:`stage` says where."""


class GpuError(PixelmapMultiviewError, RuntimeError):
    """The GPU asked for with ``gpu=`` could not be used.

    Raised when the call is made if the device cannot be opened: no CUDA driver or one
    older than CUDA 12.0, no device with that index, a device older than compute
    capability 7.5, or a build without GPU support (macOS). :attr:`stage` is then
    ``"input"``. Raised from the run if the device fails while mapping a pair, with
    :attr:`stage` ``"pairs"`` and the pair's two photo indices as ``pair``. Either way
    :attr:`reason` is ``"gpu"`` and the message is the driver's. Run again without
    ``gpu`` to use the CPU.
    """
