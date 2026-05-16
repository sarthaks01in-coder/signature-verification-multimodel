"""Merge CEDAR (data/cedar) and department (data/department) into data/combined.

Uniqueness strategy:
  CEDAR student IDs (1-55) → padded to 001-055
  Department student IDs   → +offset (default 100), then padded → 104-292
This guarantees no ID collision and a clean 3-digit / 2-digit naming scheme.
"""
import argparse, re, shutil, sys
from pathlib import Path
from tqdm import tqdm

NAME_RE = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.png$")


def copy_dataset(src_root: Path, dst_root: Path, id_offset: int, label: str):
    """Copy full_org/ and full_forg/ from src_root to dst_root, remapping IDs.

    Returns dict with per-folder counters and the set of student IDs we wrote.
    """
    counts = {"org": 0, "forg": 0, "skipped": [], "ids": set()}
    for sub in ("full_org", "full_forg"):
        src_dir = src_root / sub
        dst_dir = dst_root / sub
        if not src_dir.exists():
            print(f"  ⚠ {src_dir} missing — skipping")
            continue

        files = sorted(src_dir.iterdir())
        for f in tqdm(files, desc=f"  {label}/{sub}", unit="file"):
            if not f.is_file():
                continue
            m = NAME_RE.match(f.name)
            if not m:
                counts["skipped"].append(f.name)
                continue
            prefix, sid, seq = m.groups()
            new_id = int(sid) + id_offset
            new_name = f"{prefix}_{new_id:03d}_{int(seq):02d}.png"
            shutil.copy2(f, dst_dir / new_name)
            counts["ids"].add(new_id)
            counts["org" if sub == "full_org" else "forg"] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description="Combine CEDAR + department datasets.")
    ap.add_argument("--cedar",      default="data/cedar")
    ap.add_argument("--department", default="data/department")
    ap.add_argument("--output",     default="data/combined")
    ap.add_argument("--offset",     type=int, default=100,
                    help="ID offset added to department students (default: 100)")
    ap.add_argument("--force", action="store_true", help="overwrite existing output")
    args = ap.parse_args()

    out = Path(args.output)
    if out.exists():
        if not args.force:
            print(f"❌ {out} already exists. Use --force to overwrite.")
            return 1
        shutil.rmtree(out)
    (out / "full_org").mkdir(parents=True)
    (out / "full_forg").mkdir(parents=True)

    print(f"=== Combining datasets → {out} ===\n")
    print("Copying CEDAR (offset 0)...")
    c_stats = copy_dataset(Path(args.cedar), out, id_offset=0, label="cedar")
    print(f"\nCopying department (offset +{args.offset})...")
    d_stats = copy_dataset(Path(args.department), out, id_offset=args.offset, label="dept")

    # Verification
    org_total  = len(list((out / "full_org").iterdir()))
    forg_total = len(list((out / "full_forg").iterdir()))
    cedar_ids = sorted(c_stats["ids"])
    dept_ids  = sorted(d_stats["ids"])
    all_ids   = sorted(set(cedar_ids) | set(dept_ids))
    collisions = set(cedar_ids) & set(dept_ids)

    print("\n" + "=" * 56)
    print(f"Total combined/full_org/  files: {org_total}")
    print(f"Total combined/full_forg/ files: {forg_total}")
    print(f"Unique student IDs: {len(all_ids)} "
          f"(CEDAR contributed {len(cedar_ids)}, dept contributed {len(dept_ids)})")
    if cedar_ids:
        print(f"  CEDAR ID range: {cedar_ids[0]:03d} – {cedar_ids[-1]:03d}")
    if dept_ids:
        print(f"  Dept  ID range: {dept_ids[0]:03d} – {dept_ids[-1]:03d}")
    print(f"  ID collisions: {sorted(collisions) if collisions else 'none ✓'}")

    if c_stats["skipped"] or d_stats["skipped"]:
        skipped = c_stats["skipped"] + d_stats["skipped"]
        print(f"  ⚠ Skipped (bad filename): {len(skipped)} → {skipped[:5]}")

    # Sample filenames showing origin
    org_files = sorted((out / "full_org").iterdir())
    cedar_samples = [f.name for f in org_files if NAME_RE.match(f.name)
                     and int(NAME_RE.match(f.name).group(2)) <= 99][:3]
    dept_samples  = [f.name for f in org_files if NAME_RE.match(f.name)
                     and int(NAME_RE.match(f.name).group(2)) >= args.offset][:3]
    print(f"\n  CEDAR-origin samples: {cedar_samples}")
    print(f"  Dept-origin  samples: {dept_samples}")

    print(f"\n✅ Combined dataset ready at {out}")
    print(f"   Total students: {len(all_ids)} "
          f"(CEDAR: {len(cedar_ids)}, Department: {len(dept_ids)})")
    print(f"   Total signatures: {org_total} genuine + {forg_total} forged = "
          f"{org_total + forg_total} total")
    print(f"   Run python validate_dataset.py --data {out} to verify before training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
