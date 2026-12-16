# Building & Releasing

A release of ObsSplat is three things: the Python distributions on PyPI and GitHub Releases, the weights file on Hugging Face, and a version of this documentation site. This page covers how each is built and published, and the Docker images built from the same sources.

## Wheel and sdist

The package builds with setuptools (`setuptools>=77` and `wheel`, declared in `pyproject.toml`). From the repository root:

```bash
pip install build twine          # or: pip install -e ".[dev]", which includes build
python -m build
twine check dist/*
```

```text
Successfully built obs_splat-0.1.0.tar.gz and obs_splat-0.1.0-py3-none-any.whl
Checking dist/obs_splat-0.1.0-py3-none-any.whl: PASSED
Checking dist/obs_splat-0.1.0.tar.gz: PASSED
```

CI builds with `python -m build --no-isolation`, which uses the setuptools already installed instead of creating a separate build environment. To check a wheel the way CI does, install it into a fresh virtual environment that can see the installed PyTorch, then run the command:

```bash
python -m venv --system-site-packages /tmp/obssplat-venv
/tmp/obssplat-venv/bin/pip install --no-deps --force-reinstall dist/*.whl
/tmp/obssplat-venv/bin/obssplat info
```

### What the wheel contains

One pure-Python wheel, tagged `py3-none-any`, serves every platform. It holds the `obssplat` package, the license, and the `obssplat` console script (`obssplat.cli:main`). It contains no compiled code:

| Code | Shipped as | Compiled |
|---|---|---|
| Model, runtime, data, fine-tuning, CLI | Python | |
| GPU kernels (Triton, Gluon) | Python | By Triton, the first time each kernel is launched |
| CPU kernels | C++ sources [`obssplat/cpu/csrc/obssplat_cpu.cpp`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/cpu/csrc/obssplat_cpu.cpp) (ARM64) and [`obssplat_cpu_x86.cpp`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/cpu/csrc/obssplat_cpu_x86.cpp) (x86_64), as package data | By `torch.utils.cpp_extension`, the first time a CPU kernel runs |

Nothing is compiled when the package is installed or imported. The CPU extension is built for the host it runs on and cached by PyTorch (`$TORCH_EXTENSIONS_DIR`), so the host needs a C++ compiler and Ninja, which the CI runners and the Docker images install as `g++` and `ninja-build`. Every variant is compiled with `-O3 -fopenmp -fno-math-errno -fno-trapping-math -ffp-contract=off`; `-ffp-contract=off` keeps `a·b + c` rounding twice, as in the PyTorch references. No fast-math flag is used.

| Host | Selected when `/proc/cpuinfo` lists | Extension | Additional flags |
|---|---|---|---|
| ARM64 | `sve` and `bf16` (or `svebf16`) | `obssplat_cpu` | `-mcpu=neoverse-v2` |
| x86_64, AVX-512 with BF16 | `avx2`, `fma`, `avx512f`, `avx512bw`, `avx512vl`, `avx512dq` and `avx512_bf16` on every logical CPU | `obssplat_cpu_x86_avx512bf16` | `-std=c++20 -mavx2 -mfma -mavx512f -mavx512bw -mavx512vl -mavx512dq -mprefer-vector-width=512 -mavx512bf16` |
| x86_64, AVX-512 | The same without `avx512_bf16` | `obssplat_cpu_x86_avx512` | As above without `-mavx512bf16` |
| x86_64, AVX2 | `avx2` and `fma` on every logical CPU | `obssplat_cpu_x86_avx2` | `-std=c++20 -mavx2 -mfma` |

On other CPUs, CPU inference uses the portable PyTorch implementation and compiles nothing. See [CPU Kernels](/architecture/cpu-kernels).

The wheel depends on `numpy`, `opencv-python-headless` and `safetensors` (and `tomli` on Python 3.10). PyTorch and torchvision are not dependencies: install the CUDA or CPU build for your hardware first ([Installation](/installation/install)). The optional extras are:

| Extra | Installs | For |
|---|---|---|
| `dev` | `pytest`, `ruff`, `build` | Development |
| `eval` | `lpips` | LPIPS in `evaluate` and `finetune --loss-lpips` |
| `hub` | `huggingface-hub` | Downloads through the Hugging Face client |
| `logging` | `tensorboard`, `wandb` | Fine-tuning loggers |
| `ui` | `gradio>=4.0` | `obssplat ui` |
| `all` | `eval`, `hub`, `logging` and `ui` | |

The sdist holds the `obssplat` package with the same C++ sources, `pyproject.toml`, `README.md` and `LICENSE`. Tests, documentation, examples, apps and integrations are only in the repository. CI fails if either distribution is missing one of the two C++ sources.

## Docker images

Two Dockerfiles in [`docker/`](https://github.com/latrixlabs/obs-splat/blob/main/docker) build images from the repository. Both install FFmpeg, `g++` and `ninja-build`, copy `pyproject.toml`, `README.md`, `LICENSE`, `obssplat/`, `apps/`, `integrations/` and `examples/` into `/app`, and install the package with `pip install --no-deps .`. The entry point is `obssplat` and the default command `info`, so the arguments of `docker run` are an `obssplat` subcommand.

| | [`Dockerfile.cuda`](https://github.com/latrixlabs/obs-splat/blob/main/docker/Dockerfile.cuda) | [`Dockerfile.cpu`](https://github.com/latrixlabs/obs-splat/blob/main/docker/Dockerfile.cpu) |
|---|---|---|
| Base image | `BASE_IMAGE`, default `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` | `python:3.12-slim` |
| PyTorch | The base image's build | CPU build of `torch` and `torchvision` from the PyTorch CPU index |
| Build arguments | `BASE_IMAGE`, `EXTRAS` (default empty) | none |
| Kernels | CUDA (Triton, and Gluon when the base image's Triton has it) | ARM64 Grace and x86_64 CPU kernels |

`EXTRAS` takes a comma-separated list of the extras above, such as `ui,hub`. In the CUDA image, `torch`, `torchvision`, `numpy` and `triton` are pinned to the versions in the base image while the package and its extras are installed, so an extra cannot replace the CUDA build of PyTorch. With `eval` or `all`, `lpips` is installed with `--no-deps` for the same reason.

Build from the repository root:

```bash
# CUDA, standard PyTorch image: standard Triton kernels
docker build -f docker/Dockerfile.cuda -t obssplat:cuda .

# CUDA on an NGC PyTorch image, for the Gluon kernels of Hopper, Blackwell and Ada
docker build -f docker/Dockerfile.cuda \
    --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3 -t obssplat:cuda-ngc .

# CUDA with the Web Studio and the Hugging Face client
docker build -f docker/Dockerfile.cuda --build-arg EXTRAS=ui,hub -t obssplat:cuda-ui .

# CPU
docker build -f docker/Dockerfile.cpu -t obssplat:cpu .
```

`.dockerignore` excludes weights (`*.safetensors`, `*.pt`) and media (`*.mp4`, `*.mov`, `*.mkv`) from the build context. Mount them at run time:

```bash
# Report the backends of the image: the gluon field shows whether Gluon kernels are available
docker run --gpus all obssplat:cuda-ngc

docker run --gpus all -v "$PWD:/data" obssplat:cuda \
    upscale -i /data/in.mp4 -o /data/out.mp4 -w /data/obssplat.safetensors --scale 4

docker run -v "$PWD:/data" obssplat:cpu \
    upscale -i /data/in.mp4 -o /data/out.mp4 -w /data/obssplat.safetensors --device cpu

docker run --gpus all -p 7860:7860 -v "$PWD:/data" obssplat:cuda-ui \
    ui -w /data/obssplat.safetensors
```

See [Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui) for using the images.

## Versioning

ObsSplat follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). [CONTRIBUTING.md](https://github.com/latrixlabs/obs-splat/blob/main/CONTRIBUTING.md) requires changes to keep the public contract backward compatible: the `obssplat` v1 weights and `obssplat_lora` v1 adapter formats ([File Formats](/reference/file-formats)), the signatures of `obssplat.load_model` and `obssplat.upscale`, and the CLI subcommands. Released weights must keep loading.

[`CHANGELOG.md`](https://github.com/latrixlabs/obs-splat/blob/main/CHANGELOG.md) follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A pull request with a user-visible change adds an entry under `## [Unreleased]`. A release renames those entries to `## [X.Y.Z] - YYYY-MM-DD` and starts a new, empty `## [Unreleased]` section.

The version number appears in several files, and a release changes all of them in one commit:

| File | Field | Checked by |
|---|---|---|
| `pyproject.toml` | `version` | Release workflow, documentation workflow, unit tests |
| `obssplat/__init__.py` | `__version__` | Release workflow |
| `CITATION.cff` | `version`, `date-released` | Release workflow and unit tests (`version`) |
| `CHANGELOG.md` | `## [X.Y.Z]` heading, with `## [Unreleased]` above it | Unit tests |
| `README.md`, `MODEL_CARD.md` | `version` in the `@software` BibTeX entry | |

## Release workflow

To release version X.Y.Z:

1. Update the files in the table above and merge the change into `main`.
2. Wait for CI on that commit to pass.
3. Tag the commit and push the tag:

```bash
git tag v0.1.1
git push origin v0.1.1
```

The tag starts [`.github/workflows/release.yml`](https://github.com/latrixlabs/obs-splat/blob/main/.github/workflows/release.yml), which runs on tags matching `v*.*.*`. It can also be started by hand; a manual run on a branch builds and checks the distributions but publishes nothing, because the version check and the two publishing jobs run only for a tag.

| Job | Runs | Steps |
|---|---|---|
| Build, verify, and package distributions | Always (`ubuntu-24.04`, Python 3.12) | Checks that the tag without its `v` equals the versions in `pyproject.toml`, `obssplat/__init__.py` and `CITATION.cff`. Installs FFmpeg and CPU PyTorch, runs Ruff and the CPU unit suite, builds the wheel and sdist, runs `twine check`, checks for the C++ sources, installs the wheel into a fresh virtual environment and runs `obssplat info`. Writes `SHA256SUMS.txt` for the wheel and the sdist and uploads all three files as the `release-dist` artifact. |
| Publish GitHub Release | Tags only, after the build | Creates the GitHub Release `ObsSplat vX.Y.Z` with the wheel, the sdist and `SHA256SUMS.txt`, and generated release notes |
| Publish to PyPI | Tags only, after the build | Uploads the wheel and the sdist to [PyPI](https://pypi.org/p/obs-splat) from the `pypi` environment with Trusted Publishing: PyPI accepts a short-lived OpenID Connect token from the workflow, so no API token is stored in the repository |

A version mismatch stops the workflow before anything is built, with a message of the form `Tag v0.1.1 mismatch: {'CITATION.cff': '0.1.0'}` that lists each file whose version differs. To verify the files of a release:

```bash
gh release download v0.1.0 --repo latrixlabs/obs-splat
sha256sum -c SHA256SUMS.txt
```

## Weights

The weights are not in the Git repository or in the wheel. `obssplat.safetensors` is published in the Hugging Face repository [`latrixlabs/obs-splat`](https://huggingface.co/latrixlabs/obs-splat), and `obssplat download` fetches it from there. [`MODEL_CARD.md`](https://github.com/latrixlabs/obs-splat/blob/main/MODEL_CARD.md) is written as a Hugging Face model card; its YAML front matter holds the Hub metadata.

| Property | v0.1.0 |
|---|---|
| File | `obssplat.safetensors` |
| Size | 80,977,916 bytes (77.23 MiB) |
| Tensors | 967, FP32 |
| Metadata | `format = "obssplat"`, `format_version = "1"`, `name = "ObsSplat"`, `version = "0.1.0"`, `model_config` |
| SHA-256 | `763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf` |

The digest is recorded in two places that must agree: the SHA-256 line of `MODEL_CARD.md`, and `DEFAULT_SHA256` in [`obssplat/weights.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/weights.py). `obssplat download` checks downloads from the default repository, file name and revision `main` against `DEFAULT_SHA256` ([`download`](/reference/cli#download)). A new weights file therefore needs, in the same release:

1. The file written with `obssplat.weights.save_weights`, which stores the format metadata, the model configuration and the `version` string.
2. Its digest, from `sha256sum obssplat.safetensors`, in `DEFAULT_SHA256` and in `MODEL_CARD.md`, together with the size and tensor count.
3. The file uploaded to the Hugging Face repository.

`obssplat info -w obssplat.safetensors` shows the version stored in a weights file.

## Documentation site

The documentation is published at `https://docs.latrixlabs.com/obssplat/` with several builds side by side, as described in [`docs/.vitepress/versions.ts`](https://github.com/latrixlabs/obs-splat/blob/main/docs/.vitepress/versions.ts):

| Path | Contents |
|---|---|
| `/obssplat/` | The latest release |
| `/obssplat/vX.Y/` | One pinned copy per release line, such as `/obssplat/v0.1/`. A patch release overwrites the copy of its line. |
| `/obssplat/dev/` | The `main` branch |
| `/obssplat/versions.json` | The list of published versions |

The version switcher reads `versions.json` when a page loads, so a copy built long ago still lists the releases that came after it. Every copy names the page in the latest release as its canonical URL; the `dev/` copy is marked `noindex`, and only the latest release has a sitemap.

The `DOCS_VERSION` environment variable selects which copy a build is: unset for the site root, a release line such as `0.1` for a pinned copy, or `dev`. `DOCS_RELEASE` sets the version shown on the pages, which is otherwise read from `pyproject.toml`.

[`docs/scripts/publish.mjs`](https://github.com/latrixlabs/obs-splat/blob/main/docs/scripts/publish.mjs) builds a version and places it in a checkout of the published site:

```bash
node docs/scripts/publish.mjs release --site <dir>   # vX.Y/, plus the site root for the newest line
node docs/scripts/publish.mjs dev --site <dir>       # dev/
make -C docs publish SITE=<dir> CHANNEL=release      # the same through make
```

`<dir>` is the directory served at `/obssplat/`; `make publish` defaults to `docs/build/site/obssplat`. The `release` channel takes the version from `pyproject.toml` (or `--release X.Y.Z`) and accepts only a final version, `X.Y.Z` or `X.Y.Z.postN`; a pre-release can only be published as `dev`. It places the build in `vX.Y/` and adds the line to `versions.json`. When that line is the newest one, it also builds a copy for the site root and replaces the root with it, keeping the version directories and `versions.json`. The two halves can run separately: `--out <dir>` builds every copy a channel can need without placing it, and `--site <dir> --from <dir>` places a build made that way.

The documentation workflow, [`.github/workflows/docs.yml`](https://github.com/latrixlabs/obs-splat/blob/main/.github/workflows/docs.yml), publishes `main` to `dev/` and each release tag to its version and the site root, on the `gh-pages` branch. [`docs/scripts/push-gh-pages.sh`](https://github.com/latrixlabs/obs-splat/blob/main/docs/scripts/push-gh-pages.sh) does the placing and the push; if the push is rejected because another publish moved `gh-pages`, it places the build again on the new tip and retries, and it never force-pushes.

See [Testing](/developer/testing#documentation-build) for building and previewing the site locally.
