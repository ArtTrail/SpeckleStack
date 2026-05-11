# SpeckleStack.spec
# PyInstaller onedir build for SpeckleStack v1.3.0
# Run:  pyinstaller SpeckleStack.spec --noconfirm
# Output: dist\SpeckleStack 1.3.0\SpeckleStack.exe

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# ── Data files ────────────────────────────────────────────────────────────────
datas = []
datas += collect_data_files('astropy')
datas += collect_data_files('astropy_iers_data')
datas += collect_data_files('asdf')
datas += collect_data_files('asdf_astropy')

# stack_fits.py is loaded at runtime via sys.path -- must live beside the exe
datas += [('stack_fits.py', '.')]

# ── Hidden imports ────────────────────────────────────────────────────────────
# skimage and scipy are imported inside functions (not top-level), so
# PyInstaller's static analysis misses them.
hiddenimports = [
    'skimage.registration',
    'skimage.registration._phase_cross_correlation',
    'scipy.ndimage',
    'scipy.ndimage._interpolation',
    'matplotlib.backends.backend_tkagg',
    'matplotlib.backends._backend_tk',
    'astropy.io.fits',
    'astropy.visualization',
    'astropy.visualization.interval',
    'astropy.stats',
    'astropy.stats.sigma_clipping',
]

# ── Analysis ──────────────────────────────────────────────────────────────────
a = Analysis(
    ['specklestack.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SpeckleStack',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='SpeckleStack 1.3.0',
)
