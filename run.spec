# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec for ``run.exe``.

Build with:
    .\\.venv\\Scripts\\python.exe -m PyInstaller run.spec --noconfirm --clean

The resulting executable bundles the FastAPI app, the web UI and the
synthetic JSON dataset. It starts the same server as ``python run.py`` and
does not perform any real audio analysis.
"""

from PyInstaller.utils.hooks import collect_submodules

hiddenimports = collect_submodules("uvicorn")
hiddenimports += [
    "anyio._backends._asyncio",
    "httptools",
    "websockets",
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
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
