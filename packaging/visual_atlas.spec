# PyInstaller-Spec: `pyinstaller packaging/visual_atlas.spec` (aus dem Repo-Root)
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files

datas = collect_data_files("visual_atlas")  # static/ UI
binaries, hiddenimports = [], ["uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto",
                               "uvicorn.lifespan.on"]
# Optionale Pakete nur einbinden, wenn im Build-Environment installiert (CLIP-Variante)
for pkg in ("open_clip", "webview"):
    try:
        __import__(pkg)
    except ImportError:
        continue
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hiddenimports += h

gui = sys.platform in ("win32", "darwin")
root = Path(SPECPATH).parent
a = Analysis([str(root / "packaging" / "entry.py")], pathex=[str(root / "src")],
             datas=datas, binaries=binaries, hiddenimports=hiddenimports,
             module_collection_mode={"visual_atlas": "pyz+py"})
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VisualAtlas", console=not gui)
coll = COLLECT(exe, a.binaries, a.datas, name="VisualAtlas")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Fotoatlas.app", bundle_identifier="de.peppey.fotoatlas",
                 info_plist={"NSHighResolutionCapable": True})
