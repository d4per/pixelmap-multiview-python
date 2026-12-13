# pixelmap-multiview-python

[![PyPI](https://img.shields.io/pypi/v/pixelmap-multiview-python.svg)](https://pypi.org/project/pixelmap-multiview-python/)
[![Python versions](https://img.shields.io/pypi/pyversions/pixelmap-multiview-python.svg)](https://pypi.org/project/pixelmap-multiview-python/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Turn a set of ordinary photos of a scene into a textured 3D model.**

Python bindings for the [`pixelmap_multiview`](https://crates.io/crates/pixelmap_multiview)
Rust crate. It maps every pair of three or more photos with
[pixelmap](https://pypi.org/project/pixelmap-python/)'s dense correspondence, works out
where each photo was taken from, and fuses all of the views into one mesh. You don't need
calibration, markers or measurements.

These 23 phone photos were taken while walking once around a statue:

![Twenty-three photos of a bronze statue of a woman carrying a child, taken from all sides while walking around it](https://raw.githubusercontent.com/d4per/pixelmap/main/images/docs/landala.webp)

The mesh fused from them, shown untextured in MeshLab from three sides:

![The reconstructed 3D mesh of the statue, seen from three different angles](https://raw.githubusercontent.com/d4per/pixelmap/main/images/docs/landala3D.webp)

## Install

```console
pip install pixelmap-multiview-python            # the library; NumPy is the only dependency
pip install "pixelmap-multiview-python[images]"  # plus Pillow, for load_photos()
```

The distribution is `pixelmap-multiview-python`, and the import name is
`pixelmap_multiview`. Wheels are published for Linux (x86-64, aarch64, musl), macOS (Apple
silicon and Intel) and Windows (x86-64), for CPython 3.9 and newer. You only need a Rust
toolchain, 1.88 or newer, to build from source.

The Linux and Windows wheels can also run on an NVIDIA GPU (see
[Running on a GPU](#running-on-a-gpu)). You don't need to install anything else for
that, and they work just the same on machines without one.

## Quick start

```python
import pixelmap_multiview as pmv

photos, focal = pmv.load_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
model = pmv.reconstruct(photos, quality="medium", focal_35mm=focal)

print(model)  # <pixelmap_multiview.Model 23314 vertices, 45708 triangles, 4 of 4 photos>
model.save("out/statue.obj")  # + statue.mtl + statue_texture.png, for MeshLab or Blender
model.save("out/statue.html")  # open it in a browser and turn the model around
```

`load_photos` turns each photo upright according to its EXIF orientation and scales it
to 1200 px on the long side. It also returns the 35 mm-equivalent focal length from EXIF
when every photo records the same one. Photos from anywhere else work too: pass a list
of uint8 arrays `(H, W, 3)`, `(H, W, 4)` or `(H, W)`, or Pillow images, all the same size.

## What you get

| Attribute | Contents |
|---|---|
| `model.vertices`, `model.normals` | `(V, 3)` float64 |
| `model.triangles` | `(T, 3)` uint32, counter-clockwise seen from the normal's side |
| `model.vertex_colours` | `(V, 3)` uint8 |
| `model.texture.atlas` | `(H, W, 4)` uint8, with each part of the surface taken from the photo that sees it best |
| `model.texture.texcoords`, `.face_texcoords`, `.face_views` | the atlas mapping, OBJ convention |
| `model.intrinsics` | `fx, fy, cx, cy`, `.matrix`, and whether the focal length was provided, from EXIF, estimated or refined |
| `model.cameras` | a `Pose` per photo (`rotation`, `translation`, `centre`, `matrix`), or `None` for a photo left out |
| `model.pairs` | what two-view geometry made of each pair: coverage, relative pose, inlier ratio, and why it was rejected |

All of these are in one frame. The first camera of the best pair sits at the origin
looking along +z with +y down the image, and the distance between that pair's cameras is
the unit of length. **Nothing is metric.**

## Saving

`model.save(path)` picks the format from the suffix:

| Suffix | Writes | Opens in |
|---|---|---|
| `.obj` | textured Wavefront OBJ, plus `<stem>.mtl` and `<stem>_texture.png` | MeshLab, Blender, CloudCompare |
| `.x3d` | textured X3D, plus `<stem>_texture.png` | MeshLab, X3D viewers |
| `.glb` | binary glTF 2.0, one file with the texture embedded | Blender, Windows 3D Viewer, three.js, most game engines |
| `.html` | one web page with the textured model embedded, shown in 3D | any browser |
| `.ply` | ASCII PLY with a colour per vertex | viewers that do not load textures |

It returns every file it wrote. The `.html` page is titled after the file's stem unless you
pass `title="..."`. The model is embedded in the page, but the viewer, Google's
`<model-viewer>`, is fetched from cdn.jsdelivr.net, so opening the page needs a network
connection. Every format is turned half a revolution about x so that viewers show the
model upright; the arrays on `model` are not turned.

## Following along and stopping

A run takes minutes of work. `on_event` hears about all of it, as data rather than prose:

```python
def on_event(event):
    if event.progress is not None:  # None for log lines and dropped photos
        print(f"{event.progress:5.1%}  {event.message}")
    if isinstance(event, pmv.PairMapped):
        event.points  # (rows, cols, 2): the dense correspondence for this pair, NaN where unmapped


model = pmv.reconstruct(photos, on_event=on_event)
```

The events are `Started`, `StageProgress`, `PairProgress`, `PairMapped`, `PairRejected`,
`ViewDropped` and `Log`. Each one carries `stage`, `progress` and `message`, along with its
own fields. If `on_event` raises an exception, the run stops at the next checkpoint and
the exception propagates. Ctrl-C stops a run the same way.

To keep your own thread free, run the reconstruction as a `Job`:

```python
job = pmv.Job(photos, quality="medium")
for event in job:  # each event as it happens; ends when the run does
    print(f"{job.status.progress:.0%} {event.message}")
model = job.join()
```

For code with its own event loop, `job.next_event(timeout=0)` polls without waiting, and
`job.status` works from any thread. After `job.cancel()`, `join()` raises `CancelledError`,
well within a second.

## When a capture fails

A run that can't produce a correct model raises an exception rather than returning a
plausible-looking wrong one. Each exception names the stage that failed and says what to
change:

```python
try:
    model = pmv.reconstruct(photos)
except pmv.ReconstructionError as err:
    print(err.stage, err.reason)  # tracks too_few_tracks
    # only 338 points could be followed across three or more photos (need 500);
    # the photos share too little of the scene
    print(err)
```

`InvalidInputError` (also a `ValueError`) covers too few photos, photos of different
sizes, and photos that are too small. `ReconstructionError` covers captures that
can't be reconstructed: a camera that only turned, a flat scene, or photos with too little
in common. Match on `err.reason` rather than on the message. The failure's details
are attributes, such as `err.found` and `err.required`.

For a good capture:
- Step sideways between shots rather than turning on the spot.
- Let neighbouring photos overlap generously.
- Keep one camera at one zoom setting throughout.

## Time complexity

Mapping the pairs dominates: N photos take N(N−1)/2 pixelmap runs, so the time grows with
the square of the number of photos. Four photos make 6 pairs; the 23 photos of the statue
make 253. One pair of portrait 4:3 photos takes, by the size of the photos (width ×
height), on the CPU and with `gpu=True`:

| Quality | 600×800 | 900×1200 | 1350×1800 | 2400×3200 |
|---------|---------|----------|-----------|-----------|
| low     | 0.23 s / 0.02 s | 0.24 s / 0.02 s | 0.23 s / 0.02 s | 0.22 s / 0.02 s |
| medium  | 0.64 s / 0.06 s | 0.89 s / 0.10 s | 0.95 s / 0.10 s | 0.96 s / 0.10 s |
| high    | 0.86 s / 0.08 s | 1.50 s / 0.15 s | 2.71 s / 0.29 s | 3.53 s / 0.41 s |
| ultra   | 0.87 s / 0.08 s | 1.51 s / 0.15 s | 2.68 s / 0.29 s | 5.46 s / 0.56 s |

So the statue at `medium`, loaded at the default 1200 px, spends nearly four minutes
mapping pairs on the CPU, and under half a minute on the GPU. Each time is the pairs
stage of a run on five of the statue photos (10 pairs), timed through `on_event` and
divided by the number of pairs, with `pixelmap_multiview` 0.3.0 on a six-core Intel Core
i7-9750H laptop and its GTX 1660 Ti, the laptop in its performance power mode. Expect
other machines to be proportionally faster or slower.

pixelmap scales both photos down to a working width before matching them: 400 px for
`low`, 800 px for `medium`, 1600 px for `high` and 3200 px for `ultra`. It never scales
them up, so a preset works at the photos' own width when they are narrower than that.
That is why `low` and `medium` take about the same time whatever the size, and why `high`
and `ultra` slow down as the photos grow. `ultra` is the same as `high` until the photos
are wider than 1600 px. A wider working width also gives a denser mesh with more precise
geometry: on 900 px-wide photos `high` gives about a quarter of the points that 0.1.2 did
by scaling them up to 1600 px. Pass `load_photos` a larger `max_size` for a denser
model. Runs are deterministic: the same photos, quality and `seed` give the same model
on the CPU, and the same model on a given GPU.

## Running on a GPU

Pass `gpu=True` and pixelmap maps the pairs on an NVIDIA GPU, about ten times as fast:

```python
print(pmv.gpu_name())  # NVIDIA GeForce GTX 1660 Ti, or GpuError saying why there is none
model = pmv.reconstruct(photos, quality="high", gpu=True)
```

The rest of a run stays on the CPU, so a whole run gains less than the pairs do. Five of
the statue photos at 1350×1800 and `high` took 34 s on the CPU and 10 s with `gpu=True`;
at the default 1200 px and `medium`, 11 s and 4 s. The more photos, the larger the share
the pairs take and the more the GPU saves. `gpu` also takes a device index, such as
`gpu=1` for the second GPU, and `Job` takes it as well.

- **What it needs:** an NVIDIA GPU of compute capability 7.5 (Turing: GTX 16xx, RTX 20xx,
  T4) or newer, and a driver for CUDA 12.0 or newer (525.60 or newer on Linux, 527.41 on
  Windows), on Linux, Windows or WSL2. You don't need the CUDA toolkit: the kernels ship
  inside the wheel and the driver is loaded when a run asks for the GPU. macOS has no GPU
  support, and `pmv.GPU_SUPPORT` is `False` there.
- **When it can't be used:** the call raises `GpuError` (also a `RuntimeError`) before the
  run starts, and the message says why: no driver, an old one, no such device, or an
  older GPU. Nothing falls back to the CPU behind your back. Leave `gpu` out to use the
  CPU.
- **The device stays open.** Opening it takes about a second, so the first run that asks
  for it opens it and every later run in the process reuses it.
- **The result:** the same events, in the same order, and a model as good as the CPU's.
  It is not identical, since the GPU settles ties between equally scoring candidates
  differently, but a seed still gives the same model on the same GPU. Two pairs are mapped
  at a time, and the photos scaled for them are kept, up to 1 GiB, on the GPU and in
  memory.

## Tuning the correspondence

Two keywords pass pixelmap's neighborhood radius straight through, for a caller tuning how
each pair is mapped. They mean what they mean in pixelmap, and left at `None` pixelmap's
default of 5 applies:

```python
model = pmv.reconstruct(photos, quality="high", init_neighborhood_radius=9)
```

- `neighborhood_radius` is the radius, in working pixels, of the disc pixelmap compares
  the two photos over, in every step. A larger disc matches weakly textured or strongly
  warped regions more reliably, but blurs the mapping across depth edges, and the time per
  pair grows with its area: 9 roughly doubles it.
- `init_neighborhood_radius` is the same for the initial solve alone, the one that grows
  each pair's mapping out from its feature matches. On pixelmap's benchmarks 9 here was
  the cheap gain, for 20–30% more time per pair.

Both take an int from 1 to `pmv.MAX_NEIGHBORHOOD_RADIUS` (51). Every mapped cell becomes a
3D point, so judge a change by the model it gives rather than by pixelmap's benchmarks.

## Development

```console
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest pillow ruff numpy
maturin develop --release   # release matters: the tests run whole reconstructions
pytest
```

Building needs Rust 1.88 or newer, and no CUDA toolkit. The GPU tests run on the first CUDA
device and are skipped on a machine without one, CI included.

## License

MIT
