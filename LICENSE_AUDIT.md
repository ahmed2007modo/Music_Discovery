# Dependency and asset license audit (commercial compatibility)

**Scope:** the AI DJ Mixing Engine upgrade in this repository (`requirements.txt`
pins exactly the versions audited below). Audit date: 2026-12-24.
Verification method: PyPI metadata and installed distribution metadata
(`importlib.metadata`), source pages for the two weak-copyleft exceptions, and
runtime import checks.

**Result:** all runtime and test dependencies are commercially compatible.
No GPL/AGPL runtime or test library is used. No pretrained models, model
weights, or external audio datasets are downloaded, bundled, or used; all
features and ML models are computed locally from uploaded audio and real user
feedback.

---

## 1. Direct dependencies (`requirements.txt`)

| Package | Version | License | Source | Decision |
|---|---|---|---|---|
| fastapi | 0.165.2 | MIT | PyPI / `fastapi` | Approved |
| uvicorn | 0.55.0 | BSD-3-Clause | PyPI / `uvicorn` | Approved |
| pydantic | 2.14.4 | MIT | PyPI / `pydantic` | Approved |
| networkx | 3.7 | BSD-3-Clause | PyPI / `networkx` | Approved |
| numpy | 2.5.5 | BSD-3-Clause (+0BSD/MIT/Zlib/CC0 bundled code) | PyPI / `numpy` | Approved |
| pandas | 2.3.3 | BSD-3-Clause | PyPI / `pandas` | Approved |
| pytest | 8.4.2 | MIT | PyPI / `pytest` (test only) | Approved |
| httpx | 0.29.0 | BSD-3-Clause | PyPI / `httpx` (test only) | Approved |
| librosa | 0.10.2.post1 | ISC | PyPI / `librosa` | Approved (see `soxr` below) |
| soundfile | 0.13.1 | BSD-3-Clause | PyPI / `pysoundfile` (bundles libsndfile, LGPL-2.1+ / BSD) | Approved — see note |
| scipy | 1.18.1 | BSD-3-Clause | PyPI / `scipy` | Approved |
| scikit-learn | 1.10.0 | BSD-3-Clause | PyPI / `scikit-learn` | Approved |
| joblib | 1.6.0 | BSD-3-Clause | PyPI / `joblib` | Approved |

**libsndfile note:** the `soundfile` wheels bundle `libsndfile 1.2.2`
(LGPL-2.1-or-later with BSD-like components) as a dynamically linked native
library; `soundfile` itself is BSD-3-Clause. It is an unmodified, dynamically
linked codec library used for PCM decode (WAV, FLAC, OGG, AIFF, MP3) and
WAV/FLAC encode. No MP3 encoding and no FFmpeg dependency are used. The same
LGPL compliance conditions listed for `soxr` below apply to the bundled
`libsndfile` binary.

## 2. Transitive dependencies (installed Python packages)

All other runtime/test transitive packages are MIT, BSD-2-Clause, BSD-3-Clause,
MIT-0, Apache-2.0, `Apache-2.0 OR BSD-2-Clause`, `BSD-2-Clause AND Apache-2.0
WITH LLVM-exception`, PSF-2.0, MPL-2.0, or LGPL-2.1-or-later:

| Package | Version | License |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| audioread | 3.1.0 | MIT (never invoked by our code; no FFmpeg/GStreamer used) |
| certifi | 2026.11.20 | **MPL-2.0 — reviewed exception** |
| cffi | 2.1.1 | MIT-0 |
| charset-normalizer | 3.5.3 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| cloudpickle | 3.1.3 | BSD-3-Clause |
| colorama | 0.4.6 | BSD-3-Clause |
| decorator | 5.3.2 | BSD-2-Clause |
| h11 | 0.16.0 | MIT |
| httpcore | 1.0.9 | BSD-3-Clause |
| httptools | 0.9.0 | MIT |
| idna | 3.21 | BSD-3-Clause |
| iniconfig | 2.3.1 | MIT |
| lazy-loader | 0.6 | BSD-3-Clause |
| llvmlite | 0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| msgpack | 1.2.4 | Apache-2.0 |
| narwhals | 2.31.0 | MIT |
| numba | 0.68.1 | BSD-2-Clause |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| platformdirs | 4.16.0 | MIT |
| pluggy | 1.7.0 | MIT |
| pooch | 1.9.0 | BSD-3-Clause |
| pycparser | 3.12 | BSD-3-Clause |
| pydantic_core | 2.50.5 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| pytz | 2026.6 | MIT |
| requests | 2.34.2 | Apache-2.0 |
| soxr | 1.2.0 | **LGPL-2.1-or-later — reviewed exception** |
| starlette | 1.10.0 | BSD-3-Clause |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| typing_extensions | 4.16.0 | PSF-2.0 (permissive) |
| typing-inspection | 0.4.5 | MIT |
| tzdata | 2026.6 | Apache-2.0 |
| urllib3 | 2.8.1 | MIT |
| watchfiles | 1.3.0 | MIT |
| websockets | 17.4 | BSD-3-Clause |

### Reviewed weak-copyleft exceptions (commercially compatible)

1. **`soxr 1.2.0` — LGPL-2.1-or-later** (mandatory metadata dependency of
   `librosa 0.10.2.post1`; librosa 1.1.0 also requires it and needs Python 3.13,
   while librosa 0.9.2 requires `pkg_resources`, removed in setuptools 84).
   - `librosa.core.audio` imports `soxr` when available, and librosa's default
     `res_type="soxr_hq"` uses `soxr.resample` in some internal calls. Our code
     never imports or calls `soxr` directly: all explicit resampling in
     `app/transition_renderer.py` uses `scipy.signal.resample_poly`, and all
     WAV/FLAC I/O uses `soundfile`.
   - **Review decision:** LGPL-2.1-or-later explicitly permits commercial and
     proprietary use, modification (under LGPL terms for the library itself),
     and redistribution of an unmodified, dynamically linked library. This is
     not GPL/AGPL and does not require releasing our application source code.
   - **Compliance obligations when distributing:** keep the `soxr` LGPL-2.1
     license/copyright notices with the distribution, do not statically link or
     modify `soxr` without publishing those modifications under LGPL-2.1-or-later,
     and allow relinking against an updated `soxr` (standard for wheels and
     PyInstaller one-file bundles that extract the unmodified `.pyd`/`.so`).
     This repository ships its full source and `requirements.txt`, satisfying
     these conditions. Prefer `--resample` alternatives / `scipy` if a policy
     forbids even LGPL transitive dependencies.
2. **`certifi 2026.11.20` — MPL-2.0** (transitive TLS CA bundle from `httpx` /
   `requests`). File-level weak copyleft: unmodified MPL-2.0 files may be
   distributed in commercial closed-source products provided their license
   notices remain intact and modifications to MPL-covered files are published
   under MPL-2.0. We do not modify `certifi`.
3. **`typing_extensions 4.16.0` — PSF-2.0** (Python Software Foundation
   permissive license; reviewed as commercially compatible).

### Optional build tool (not a runtime dependency)

`PyInstaller 6.22.3` (GPLv2-or-later **with the PyInstaller special exception**
explicitly permitting use to build and distribute commercial/non-GPL
applications), plus `pyinstaller-hooks-contrib` (Apache-2.0 option),
`altgraph` (MIT), `pefile` (MIT), `pywin32-ctypes` (BSD-3-Clause). These are
only used if you rebuild `run.exe` via the documented PyInstaller command; they
are not imported by the application and are not in `requirements.txt`.

`UPX 5.3.1` is an optional **build-time** executable packer used to keep the
single-file `run.exe` below GitHub's 100 MiB limit. UPX is GPLv2-or-later with
the **UPX special exception** explicitly permitting distribution of packed
commercial/non-GPL outputs; the UPX tool itself is not bundled or shipped in
`run.exe` (it only compresses DLLs at build time and those DLLs unpack unchanged
at runtime, so the LGPL notices and relinkability obligations above still
apply).

---

## 3. Models, weights, and datasets

| Asset | Origin | License / status |
|---|---|---|
| `data/songs.json`, `data/catalog.json` | Generated by `scripts/generate_sample_data.py` in this repo | Original synthetic project data; no third-party audio, metadata, or recordings |
| Audio analysis | Computed on demand from user-uploaded files | User supplies their own audio and rights; no bundled audio |
| ML models (`user_data/models/*.joblib`) | Trained locally with Scikit-learn on user feedback stored in SQLite | Project-generated artifacts; no pretrained weights |
| Feature representations | MFCC, chroma, spectral, rhythm, energy computed with Librosa/NumPy/SciPy | No CLAP/OpenL3 embeddings, no downloaded models |
| `web/swagger/swagger-ui-bundle.js`, `swagger-ui.css`, `LICENSE` | Vendored from `swagger-ui-dist@5.36.0` (npm/jsDelivr), served locally at `/swagger-assets` | **Apache-2.0** (permissive; full license text in `web/swagger/LICENSE`). UI-only static assets, no runtime Python dependency, no CDN calls |

## 4. Forbidden technologies — verification

| Forbidden item | Status |
|---|---|
| Demucs, stem separation | **Absent.** Vocal activity is a spectral density likelihood estimate only (`app/audio_features.py`), never stem separation. |
| Essentia | **Absent.** Equivalent descriptors are computed with Librosa/SciPy. |
| Rubber Band | **Absent.** Pitch-preserving time stretch uses Librosa phase vocoder. |
| CLAP / audio embeddings | **Absent.** Project-specific numeric MFCC/chroma/spectral/rhythm/energy vectors compared with Scikit-learn. |
| FFmpeg / ffprobe / libmp3lame | **Absent.** No subprocess call, no binary, no transitive Python dependency; output WAV/FLAC via SoundFile. `audioread` is installed by librosa but never invoked; `ffmpeg_bin`/`ffprobe_bin` settings are empty compatibility fields. |
| GPL / AGPL | **Absent** from runtime/test dependencies. Build-only PyInstaller and optional UPX both use their special commercial distribution exceptions. |
| Commercial-only / non-commercial-only libs, models, datasets | **Absent.** |
| Pretrained weights without verified commercial rights | **Absent** (no pretrained weights at all). |
| PyTorch, PostgreSQL, Docker, MLflow, vector DBs | **Absent.** Persistence is SQLite; ML is Scikit-learn + joblib. |

Re-run this audit whenever requirements change:

```powershell
.\.venv\Scripts\python.exe -m pip list --format=freeze
```
