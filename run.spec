# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec for ``run.exe``.

Build with:
    .\\.venv\\Scripts\\python.exe -m PyInstaller run.spec --noconfirm --clean

The resulting executable bundles the FastAPI app, the web UI, the catalog
data and the AI DJ Mixing Engine. It starts the same server as ``python run.py``.
"""

from PyInstaller.utils.hooks import collect_submodules

hiddenimports = collect_submodules("uvicorn")
hiddenimports += collect_submodules("librosa")
hiddenimports += [
    "anyio._backends._asyncio",
    "httptools",
    "websockets",
    "soundfile",
    "soxr",
    "joblib",
    "llvmlite.binding",
    "audioread",
    "sklearn.ensemble._forest",
    "sklearn.ensemble._weight_boosting",
    "sklearn.pipeline",
    "sklearn.preprocessing._data",
    "sklearn.metrics._classification",
    "sklearn.metrics._regression",
    "sklearn.model_selection._split",
]

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=[],
    datas=[
        ("data/songs.json", "data"),
        ("data/catalog.json", "data"),
        ("web/index.html", "web"),
        ("web/styles.css", "web"),
        ("web/app.js", "web"),
        ("web/swagger", "web/swagger"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pandas",
        "matplotlib",
        "tkinter",
        "pytest",
        "_pytest",
        "pygments",
        "IPython",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="run",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
