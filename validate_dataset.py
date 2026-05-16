import argparse, re, random, statistics
from pathlib import Path
import numpy as np
from PIL import Image

_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default="data/department",
                 help="root folder containing full_org/ and full_forg/")
_args = _ap.parse_args()
_ROOT = Path(_args.data)
ORG  = _ROOT / "full_org"
FORG = _ROOT / "full_forg"
PAT_ORG  = re.compile(r"^original_(\d{3})_(\d{2})\.png$")
PAT_FORG = re.compile(r"^forgeries_(\d{3})_(\d{2})\.png$")
issues = []

def sids(files, pat):
    return {int(pat.match(f.name).group(1)) for f in files if pat.match(f.name)}

def counts_by_sid(files, pat):
    c = {}
    for f in files:
        m = pat.match(f.name)
        if m: c.setdefault(int(m.group(1)), 0); c[int(m.group(1))] += 1
    return c

print("=" * 54, "\nSIGNATURE DATASET VALIDATOR\n" + "=" * 54)

# 1. Folder existence
print(f"\n[1] Folder existence  (root: {_ROOT})")
for d, lbl in [(ORG, "full_org"), (FORG, "full_forg")]:
    ok = d.exists()
    print(f"  {'✓' if ok else '✗'} {d}/")
    if not ok: print("❌ DATASET BROKEN — folder missing."); raise SystemExit(1)

org_f  = sorted(ORG.glob("*.png"))
forg_f = sorted(FORG.glob("*.png"))

# 2. Filename compliance
print("\n[2] Filename pattern compliance")
for files, pat, lbl in [(org_f, PAT_ORG, "full_org"), (forg_f, PAT_FORG, "full_forg")]:
    bad = [f.name for f in files if not pat.match(f.name)]
    print(f"  {lbl} non-matching: {len(bad)}")
    if bad: issues.append(f"Non-matching in {lbl}: {bad[:5]}{'…' if len(bad)>5 else ''}")

# 3. File counts & student sets
print("\n[3] File counts")
ids_o, ids_f  = sids(org_f, PAT_ORG), sids(forg_f, PAT_FORG)
both, only_o, only_f = ids_o & ids_f, ids_o - ids_f, ids_f - ids_o
print(f"  Genuine: {len(org_f)}  Forged: {len(forg_f)}")
print(f"  Genuine-only students : {sorted(only_o)  or 'none'}")
print(f"  Forged-only  students : {sorted(only_f) or 'none'}")
print(f"  Students in BOTH (usable): {len(both)}")

# 4. Per-student counts
print("\n[4] Per-student counts")
gc, fc = counts_by_sid(org_f, PAT_ORG), counts_by_sid(forg_f, PAT_FORG)
for sid in sorted(both):
    g, f = gc.get(sid, 0), fc.get(sid, 0)
    flag = " ⚠" if g < 5 or f < 3 else ""
    print(f"  student_{sid:03d}: G={g}, F={f}{flag}")
    if flag: issues.append(f"student_{sid:03d} below threshold (G={g}, F={f})")
for lbl, vals in [("Genuine", list(gc.values())), ("Forged", list(fc.values()))]:
    print(f"  {lbl} — min:{min(vals)} max:{max(vals)} "
          f"median:{statistics.median(vals):.1f} mean:{statistics.mean(vals):.2f}")

# 5. Image integrity
print("\n[5] Image integrity (5 random samples each)")
for files, lbl in [(org_f, "Original"), (forg_f, "Forged")]:
    print(f"  {lbl}:")
    for p in random.sample(files, min(5, len(files))):
        img = np.array(Image.open(p)); h, w = img.shape[:2]
        print(f"    {p.name}: {w}×{h}px")
        if h < 50 or w < 50: issues.append(f"Tiny image: {p.name}")

# 6. Preprocessing test
print("\n[6] Preprocessing test")
try:
    from preprocess import preprocess
    out = preprocess(str(random.choice(org_f)))
    if isinstance(out, np.ndarray) and out.shape == (150, 220) and out.dtype == np.float32:
        print(f"  ✓ preprocess() → shape={out.shape} dtype={out.dtype}")
    else:
        issues.append(f"preprocess() output wrong: shape={getattr(out,'shape','?')} dtype={getattr(out,'dtype','?')}")
except ModuleNotFoundError:
    print("  ⚠  preprocess.py not found — skipping"); issues.append("preprocess.py missing")
except Exception as e:
    issues.append(f"preprocess() error: {e}")

# Final verdict
total, usable = len(org_f) + len(forg_f), len(both)
train_s, test_s = round(usable * 0.8), usable - round(usable * 0.8)
print("\n" + "=" * 54)
if issues:
    print("⚠️  ISSUES FOUND" if not any("missing folder" in i for i in issues) else "❌ DATASET BROKEN")
    for i in issues: print(f"  • {i}")
else:
    print("✅ READY FOR TRAINING")
print(f"""
┌─────────────────────────────────┬────────┐
│ Total students with usable data │ {usable:<6} │
│ Total genuine signatures        │ {len(org_f):<6} │
│ Total forged signatures         │ {len(forg_f):<6} │
│ Total dataset size              │ {total:<6} │
│ Estimated train/test split      │ {train_s}/{test_s}{"  " if test_s < 10 else " "}   │
└─────────────────────────────────┴────────┘""")
