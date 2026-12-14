# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

hiddenimports = [
    "sklearn.preprocessing._data",
    "sklearn.feature_selection._univariate_selection",
    "sklearn.ensemble._forest",
    "sklearn.tree._classes",
    "sklearn.tree._tree",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "scipy.special._ufuncs",
    "scipy._lib.messagestream",
    "threadpoolctl",
]

datas = [
    ("templates", "templates"),
    ("artifacts/scaler.joblib", "artifacts"),
    ("artifacts/selector.joblib", "artifacts"),
    ("artifacts/diabetes_model.joblib", "artifacts"),
]
datas += collect_data_files("tzdata")

binaries = []
binaries += collect_dynamic_libs("sklearn")
binaries += collect_dynamic_libs("scipy")

excludes = [
    "matplotlib",
    "seaborn",
    "xgboost",
    "PIL",
    "tkinter",
    "pytest",
    "IPython",
    "PyQt5",
    "PyQt6",
    "PySide6",
]

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DiabetesPredictor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DiabetesPredictor",
)
