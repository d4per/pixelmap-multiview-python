"""The ``gpu`` keyword: checked like any other setting, and a model on a real device.

The tests that run on a device are skipped on a machine without one, which includes CI.
"""

import sys

import numpy as np
import pixelmap_multiview as pmv
import pytest


def _device():
    try:
        return pmv.gpu_name(0)
    except pmv.GpuError:
        return None


DEVICE = _device()
needs_device = pytest.mark.skipif(DEVICE is None, reason="no usable CUDA device")


def test_gpu_support_is_built_everywhere_but_macos():
    assert pmv.GPU_SUPPORT is (sys.platform != "darwin")


@pytest.mark.parametrize("gpu", [1.0, "0", [0]])
def test_gpu_must_be_a_bool_or_an_index(small_photos, gpu):
    with pytest.raises(TypeError, match="gpu"):
        pmv.reconstruct(small_photos, gpu=gpu)


def test_gpu_must_not_be_negative(small_photos):
    with pytest.raises(ValueError, match="gpu"):
        pmv.reconstruct(small_photos, gpu=-1)


@pytest.mark.parametrize("device", [True, 0.0, -1])
def test_gpu_name_takes_an_index(device):
    with pytest.raises((TypeError, ValueError)):
        pmv.gpu_name(device)


def test_a_device_that_is_not_there_raises_before_the_run(small_photos):
    events = []
    with pytest.raises(pmv.GpuError) as caught:
        pmv.reconstruct(small_photos, gpu=99, on_event=events.append)
    err = caught.value
    assert isinstance(err, RuntimeError)
    assert (err.stage, err.reason) == ("input", "gpu")
    assert events == [], "the run should not have started"


def test_a_job_opens_its_device_before_starting(small_photos):
    with pytest.raises(pmv.GpuError):
        pmv.Job(small_photos, gpu=99)


@pytest.mark.parametrize("gpu", [None, False])
def test_no_gpu_is_the_cpu(small_photos, gpu):
    class Stop(Exception):
        pass

    def stop(event):
        raise Stop

    with pytest.raises(Stop):
        pmv.reconstruct(small_photos, gpu=gpu, on_event=stop)


@needs_device
def test_gpu_name_names_the_device():
    assert isinstance(DEVICE, str) and DEVICE


@pytest.fixture(scope="module")
def gpu_recorded(photos):
    events = []
    model = pmv.reconstruct(photos, gpu=True, on_event=events.append)
    return model, events


@needs_device
def test_a_model_on_the_gpu_places_every_photo(gpu_recorded, model):
    gpu_model, _ = gpu_recorded
    assert gpu_model.connected == [0, 1, 2, 3]
    assert all(camera is not None for camera in gpu_model.cameras)
    # As good as the CPU's, not identical: within a factor of two in size.
    assert 0.5 < len(gpu_model.vertices) / len(model.vertices) < 2.0


@needs_device
def test_the_gpu_reports_the_same_events_as_the_cpu(gpu_recorded, events):
    # Two pairs are mapped at a time on a device, but reported as if one after another.
    def pair_events(recorded):
        kinds = (pmv.PairProgress, pmv.PairMapped)
        return [(type(e).__name__, e.pair) for e in recorded if isinstance(e, kinds)]

    assert pair_events(gpu_recorded[1]) == pair_events(events)


@needs_device
def test_a_seed_gives_the_same_model_on_the_same_device(gpu_recorded, photos):
    again = pmv.Job(photos, gpu=0).join()
    assert np.array_equal(again.vertices, gpu_recorded[0].vertices)
