//! CUDA devices for `Options::gpu`.
//!
//! pixelmap has a GPU engine on Linux and Windows only, so on macOS the crate is built
//! without it and asking for a device raises `GpuError` instead.

use pixelmap_multiview::Options;
use pyo3::prelude::*;

#[cfg(not(target_os = "macos"))]
mod imp {
    use std::sync::Mutex;

    use pixelmap_multiview::pixelmap::Gpu;
    use pyo3::prelude::*;

    use crate::errors::gpu_error;

    /// Every device opened so far, by ordinal. Opening one takes most of a second and a
    /// `Gpu` keeps its context, so each is opened once and serves every later run.
    static DEVICES: Mutex<Vec<(usize, Gpu)>> = Mutex::new(Vec::new());

    pub fn device(py: Python<'_>, ordinal: usize) -> PyResult<Gpu> {
        let opened = py.detach(|| {
            // Held while opening, so two threads asking at once open the device once.
            let mut devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, gpu)) = devices.iter().find(|(o, _)| *o == ordinal) {
                return Ok(gpu.clone());
            }
            let gpu = Gpu::with_ordinal(ordinal)?;
            devices.push((ordinal, gpu.clone()));
            Ok(gpu)
        });
        opened.map_err(|err: pixelmap_multiview::pixelmap::Error| {
            gpu_error(py, &err.to_string(), "input", None)
        })
    }

    pub fn name(py: Python<'_>, ordinal: usize) -> PyResult<String> {
        Ok(device(py, ordinal)?.name().to_owned())
    }

    pub fn apply(
        py: Python<'_>,
        options: pixelmap_multiview::Options,
        ordinal: usize,
    ) -> PyResult<pixelmap_multiview::Options> {
        Ok(options.gpu(device(py, ordinal)?))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use pyo3::prelude::*;

    use crate::errors::gpu_error;

    fn unsupported(py: Python<'_>) -> PyErr {
        gpu_error(
            py,
            "this build has no GPU support: pixelmap runs on CUDA devices on Linux and \
             Windows only",
            "input",
            None,
        )
    }

    pub fn name(py: Python<'_>, _ordinal: usize) -> PyResult<String> {
        Err(unsupported(py))
    }

    pub fn apply(
        py: Python<'_>,
        _options: pixelmap_multiview::Options,
        _ordinal: usize,
    ) -> PyResult<pixelmap_multiview::Options> {
        Err(unsupported(py))
    }
}

/// Whether this build can run pixelmap on a GPU at all, device or not.
pub const SUPPORTED: bool = cfg!(not(target_os = "macos"));

/// `options`, set to run every pair on CUDA device `ordinal`, or left on the CPU for
/// `None`. Raises `GpuError` if the device cannot be opened.
pub fn apply(py: Python<'_>, options: Options, ordinal: Option<usize>) -> PyResult<Options> {
    match ordinal {
        Some(ordinal) => imp::apply(py, options, ordinal),
        None => Ok(options),
    }
}

/// The name of CUDA device `ordinal`, opening it if no run has yet. Raises `GpuError`
/// if it cannot be opened.
#[pyfunction]
#[pyo3(signature = (ordinal))]
pub fn gpu_name(py: Python<'_>, ordinal: usize) -> PyResult<String> {
    imp::name(py, ordinal)
}
