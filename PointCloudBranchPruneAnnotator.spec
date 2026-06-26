# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

# List of scripts to package into individual executables
script_files = [
    ('Annotator', 'Annotator.py'),
    ('FilterExplorer', 'FilterExplorer.py'),
    ('ReconstructionLabeler', 'ReconstructionLabeler.py'),
    ('SceneLabeler', 'SceneLabeler.py')
]

analyses = []
for name, file in script_files:
    a = Analysis(
        [file],
        pathex=[],
        binaries=[],
        datas=[],
        hiddenimports=[],
        hookspath=[],
        hooksconfig={},
        runtime_hooks=[],
        excludes=[],
        win_no_prefer_redirects=False,
        win_private_assemblies=False,
        cipher=block_cipher,
        noarchive=False,
    )
    analyses.append((name, a))

# MERGE is required to share dependencies between multiple executables
merge_args = tuple((a, name, name) for name, a in analyses)
MERGE(*merge_args)

exes = []
for name, a in analyses:
    pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=name,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        console=True, # Will show terminal window. Change to False if you want purely GUI
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    exes.append((exe, a))

# A single COLLECT block puts all the executables into one shared folder.
# In this case, "PointCloudTools".
collect_args = []
for exe, a in exes:
    collect_args.extend([exe, a.binaries, a.zipfiles, a.datas])

coll = COLLECT(
    *collect_args,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='PointCloudTools',
)
