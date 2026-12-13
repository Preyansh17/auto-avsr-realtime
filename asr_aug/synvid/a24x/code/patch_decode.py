"""PLAN 7.24a L2: build a24x/code/a24x_decode.py from a23/code/a23_decode.py (source untouched; md5 of both appended to
patch_md5.json). Adds single-view photometric views; every one maps grey levels of NON-MISSING frames only (missing frames
keep their stored value, which normalises to 0) and leaves out-of-frame pixels (a23_crop warp geometry) at their stored 0:
  pm      (g - m_clip) * s_real / s_clip + m_real        (m, s of the clip from a24x/l/maps.json, valid pixels)
  pm_all  same with the row-weighted training reference (descriptive)
  pmx     clip i mapped with the (m, s) of maps.pmx_source[i] (placebo, fixed derangement, random.Random(20261203))
  pmh     offline clips mapped to the in-home median (m, s) (reverse control)
  b-24 b-12 b+12 b+24      brightness shift
  c0.75 c0.87 c1.15 c1.30  contrast about the clip mean m_clip
  g0.70 g1.42              gamma: 255 * (g / 255) ** gamma
all clipped to 0-255, then the usual centre-88 crop and normalise. --maps is required for these views. One view per call.
usage: python patch_decode.py <synvid root>
"""
import hashlib, json, sys
from pathlib import Path

SV = Path(sys.argv[1]); src = SV / "a23/code/a23_decode.py"; out = SV / "a24x/code/a24x_decode.py"
s = src.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)


rep('VIEWS_ALL = ["id", "sp0.9", "sp1.1", "sx-3", "sx+3", "sy-3", "sy+3", "trs2", "tre2"]\n',
    'VIEWS_ALL = ["id", "sp0.9", "sp1.1", "sx-3", "sx+3", "sy-3", "sy+3", "trs2", "tre2"]\n'
    'PHOTO = ["pm", "pm_all", "pmx", "pmh", "b-24", "b-12", "b+12", "b+24", "c0.75", "c0.87", "c1.15", "c1.30", "g0.70", "g1.42"]  # PLAN 7.24 L2\n'
    'VIEWS_ALL = VIEWS_ALL + PHOTO\n'
    'MAPS = None\n'
    'UV96 = np.arange(96, dtype=np.float64)\n\n\n'
    'def oof_mask(d):\n'
    '    """(T,96,96) bool, box pixels whose devcrop warp source lies outside the camera image (a23_crop.geom)."""\n'
    '    M = d["matrix"].astype(np.float64); C = d["center"].astype(np.float64); W = float(d["width"]); H = float(d["height"])\n'
    '    out = np.zeros((len(M), 96, 96), bool); fin = np.isfinite(M).all((1, 2)) & np.isfinite(C).all(1)\n'
    '    for t in np.where(fin)[0]:\n'
    '        px, py = np.meshgrid(int(round(C[t, 0] - 48)) + UV96, int(round(C[t, 1] - 48)) + UV96)\n'
    '        inv = np.linalg.inv(M[t, :, :2]); dx, dy = px - M[t, 0, 2], py - M[t, 1, 2]\n'
    '        sx = inv[0, 0] * dx + inv[0, 1] * dy; sy = inv[1, 0] * dx + inv[1, 1] * dy\n'
    '        out[t] = (sx < 0) | (sx >= W) | (sy < 0) | (sy >= H)\n'
    '    return out\n\n\n'
    'def photo_view(g, name, role, key, path):\n'
    '    """PLAN 7.24 L2 photometric view of gray96 g (T,96,96); identity for every non-photometric view."""\n'
    '    if name not in PHOTO:\n'
    '        return g\n'
    '    d = np.load(path, allow_pickle=True); miss = d["missing"].astype(bool); oof = oof_mask(d)\n'
    '    assert len(miss) == len(g), (key, len(miss), len(g))\n'
    '    sel = (~miss)[:, None, None] & ~oof\n'
    '    cl = MAPS["clips"].get(role, {})\n'
    '    if key not in cl:  # no valid pixel in the clip (L1 skipped it): nothing to map\n'
    '        return g\n'
    '    m_c, s_c = cl[key]; ref = MAPS["ref"]\n'
    '    if name in ("pm", "pm_all", "pmx", "pmh"):\n'
    '        if name == "pmx":\n'
    '            assert role == "a20_home"; m_c, s_c = MAPS["clips"][role][MAPS["pmx_source"][key]]\n'
    '        if name == "pmh":\n'
    '            assert role != "a20_home"\n'
    '        R = {"pm": ref["ref_real"], "pm_all": ref["ref_all"], "pmx": ref["ref_real"], "pmh": ref["home_median"]}[name]\n'
    '        f = lambda x: (x - m_c) * (R["s"] / s_c) + R["m"]\n'
    '    elif name[0] == "b":\n'
    '        f = lambda x: x + float(name[1:])\n'
    '    elif name[0] == "c":\n'
    '        f = lambda x: (x - m_c) * float(name[1:]) + m_c\n'
    '    else:\n'
    '        f = lambda x: 255.0 * (np.clip(x, 0, 255) / 255.0) ** float(name[1:])\n'
    '    h = g.copy(); h[sel] = np.clip(f(g[sel].astype(np.float64)), 0, 255).astype(g.dtype)\n'
    '    return h\n')
rep('    if name == "id":\n        return g[:, 4:92, 4:92]\n',
    '    if name == "id" or name in PHOTO:  # photometric views are applied before view_gray (photo_view)\n        return g[:, 4:92, 4:92]\n')
rep('    ap.add_argument("--check-forced", type=int, default=0)\n',
    '    ap.add_argument("--check-forced", type=int, default=0)\n'
    '    ap.add_argument("--maps", type=Path, default=None, help="PLAN 7.24 L2: a24x/l/maps.json (needed by the photometric views)")\n')
rep('    assert a.bn == "stock" or views == ["id"], "BN modes decode with views=id only"\n',
    '    assert a.bn == "stock" or views == ["id"], "BN modes decode with views=id only"\n'
    '    global MAPS\n'
    '    if any(v in PHOTO for v in views):\n'
    '        assert len(views) == 1 and a.maps, "photometric views: one view per call, --maps required"\n'
    '        MAPS = json.loads(a.maps.read_text())\n')
rep('                    x = s3d_video.normalise(view_gray(g, vn)).unsqueeze(0).to(dev)\n',
    '                    x = s3d_video.normalise(view_gray(photo_view(g, vn, role, key, paths[key]), vn)).unsqueeze(0).to(dev)\n')
out.write_text(s)
md5 = lambda b: hashlib.md5(b).hexdigest()
pm = SV / "a24x/code/patch_md5.json"; rec = json.loads(pm.read_text()) if pm.exists() else {}
rec["a24x_decode.py"] = {"src": str(src), "src_md5": md5(src.read_bytes()), "out_md5": md5(s.encode())}
pm.write_text(json.dumps(rec, indent=1) + "\n"); print(rec["a24x_decode.py"])
