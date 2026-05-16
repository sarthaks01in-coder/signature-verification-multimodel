"""Normalize raw signature data into the layout the training code expects.

Reads:  data/department_raw/{Original,Forged}/  (read-only backup)
Writes: data/department/{full_org,full_forg}/   (canonical PNGs)

Filename canonical form:
    full_org/original_<sid:03>_<seq:02>.png
    full_forg/forgeries_<sid:03>_<seq:02>.png
"""
import argparse, re, sys
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from pillow_heif import register_heif_opener

register_heif_opener()  # lets PIL.Image.open() handle .heic natively

# Files we silently skip (not signatures)
NON_IMAGE_EXTS = {".pdf", ".doc", ".docx", ".txt", ".xlsx", ".ds_store"}
ACCEPTED_EXTS  = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".heic"}

# Canonical filename pattern (after lowercasing + double-ext strip + stray-jpg fix)
# 'orignal' typo accepted — mapped to 'original' below.
NAME_RE = re.compile(
    r"^(original|orignal|forged|forgeries)_(\d+)_(\d+)\.(png|jpg|jpeg|jpe|jfif|heic)$"
)
# Catches 'original_192_1jpg.jpg' style — stray 'jpg' glued to the seq number.
STRAY_JPG_RE = re.compile(
    r"^(original|orignal|forged|forgeries)_(\d+)_(\d+)jpg\.(png|jpg|jpeg|jpe|jfif|heic)$"
)
PREFIX_MAP = {
    "original": "original", "orignal": "original",
    "forged": "forgeries", "forgeries": "forgeries",
}


def normalize_name(raw: str):
    """Lowercase, collapse double extensions, repair stray 'jpg', parse → (canonical_name, kind) or None."""
    name = raw.lower()
    # Collapse double extensions like 'foo.jpeg.jpg' → 'foo.jpg' (keep the last one)
    parts = name.split(".")
    if len(parts) > 2 and parts[-2] in {"png", "jpg", "jpeg", "jpe", "jfif", "heic"}:
        name = ".".join(parts[:-2] + [parts[-1]])
    # Repair 'original_192_1jpg.jpg' → 'original_192_1.jpg' (stray 'jpg' before extension)
    m_stray = STRAY_JPG_RE.match(name)
    if m_stray:
        prefix, sid, seq, ext = m_stray.groups()
        name = f"{prefix}_{sid}_{seq}.{ext}"
    m = NAME_RE.match(name)
    if not m:
        return None
    prefix, sid, seq, _ext = m.groups()
    canonical_prefix = PREFIX_MAP[prefix]
    return f"{canonical_prefix}_{int(sid):03d}_{int(seq):02d}.png", canonical_prefix


def is_skip_file(p: Path) -> bool:
    """Hidden, temp, or known non-image extensions."""
    n = p.name
    if n.startswith(".") or n.startswith("~$"):
        return True
    return p.suffix.lower() in NON_IMAGE_EXTS


def process_folder(src: Path, dst: Path, expected_prefix: str, dry: bool, force: bool, log):
    """Walk src, write canonicalized PNGs to dst. Returns counters."""
    stats = {"ok": 0, "skip_nonimg": [], "skip_malformed": [], "failed": [], "sids": set()}
    if not src.exists():
        log.write(f"[ERROR] Source folder missing: {src}\n")
        return stats

    files = sorted(src.iterdir())
    for f in tqdm(files, desc=f"  {src.name}", unit="file"):
        if not f.is_file():
            continue
        if is_skip_file(f):
            stats["skip_nonimg"].append(f.name)
            log.write(f"[SKIP-NONIMG] {f.name}\n")
            continue

        parsed = normalize_name(f.name)
        if parsed is None:
            stats["skip_malformed"].append(f.name)
            log.write(f"[SKIP-MALFORMED] {f.name}\n")
            continue

        canonical, prefix = parsed
        if prefix != expected_prefix:
            # File ended up in the wrong folder (e.g. an "original_*" inside Forged/) — skip
            stats["skip_malformed"].append(f"{f.name} (wrong folder)")
            log.write(f"[SKIP-WRONGFOLDER] {f.name} parsed as {prefix}\n")
            continue

        out_path = dst / canonical
        if out_path.exists() and not force and not dry:
            log.write(f"[EXISTS] {canonical} (use --force to overwrite)\n")
            stats["failed"].append(f"{f.name} → {canonical} (exists)")
            continue

        # Track student id from canonical name
        sid = int(canonical.split("_")[1])
        stats["sids"].add(sid)

        if dry:
            log.write(f"[DRYRUN] {f.name} → {canonical}\n")
            stats["ok"] += 1
            continue

        # Open + re-encode as PNG. RGB conversion ensures HEIC/grayscale/CMYK all save cleanly.
        try:
            with Image.open(f) as img:
                img = img.convert("RGB")
                img.save(out_path, format="PNG", optimize=True)
            stats["ok"] += 1
            log.write(f"[OK] {f.name} → {canonical}\n")
        except (UnidentifiedImageError, OSError, ValueError) as e:
            stats["failed"].append(f"{f.name} ({type(e).__name__}: {e})")
            log.write(f"[FAIL] {f.name}: {e}\n")

    return stats


def main():
    ap = argparse.ArgumentParser(description="Normalize raw signature dataset.")
    ap.add_argument("--raw", default="data/department_raw")
    ap.add_argument("--out", default="data/department")
    ap.add_argument("--dry-run", action="store_true", help="preview without writing")
    ap.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    org_src,  forg_src  = raw / "Original", raw / "Forged"
    org_dst,  forg_dst  = out / "full_org", out / "full_forg"

    if not args.dry_run:
        org_dst.mkdir(parents=True, exist_ok=True)
        forg_dst.mkdir(parents=True, exist_ok=True)

    mode = "DRY-RUN" if args.dry_run else "WRITE"
    print(f"=== Normalizing dataset ({mode}) ===")
    print(f"  raw: {raw}\n  out: {out}\n")

    log_path = Path("normalize_log.txt")
    with log_path.open("w") as log:
        log.write(f"# Normalize run — mode={mode}\n")
        print("Processing Original/ → full_org/")
        s_org  = process_folder(org_src,  org_dst,  "original",  args.dry_run, args.force, log)
        print("Processing Forged/ → full_forg/")
        s_forg = process_folder(forg_src, forg_dst, "forgeries", args.dry_run, args.force, log)

    # Aggregate report
    total_ok       = s_org["ok"] + s_forg["ok"]
    skip_nonimg    = s_org["skip_nonimg"] + s_forg["skip_nonimg"]
    skip_malformed = s_org["skip_malformed"] + s_forg["skip_malformed"]
    failed         = s_org["failed"] + s_forg["failed"]
    all_sids       = sorted(s_org["sids"] | s_forg["sids"])

    print("\n" + "=" * 56)
    print(f"✅ Processed successfully:      {total_ok} files")
    print(f"⚠️  Skipped non-image files:     {len(skip_nonimg)}"
          + (f"  e.g. {skip_nonimg[:3]}" if skip_nonimg else ""))
    print(f"⚠️  Skipped malformed filenames: {len(skip_malformed)}")
    for n in skip_malformed[:10]:
        print(f"     • {n}")
    print(f"❌ Failed to load:              {len(failed)}")
    for n in failed[:10]:
        print(f"     • {n}")
    print(f"📊 Genuine output: {s_org['ok']}  |  Forged output: {s_forg['ok']}")
    print(f"📊 Unique student IDs: {len(all_sids)} — "
          f"{[f'{s:03d}' for s in all_sids]}")
    print(f"\nFull per-file log → {log_path}")

    if args.dry_run:
        print("\n(dry-run — no files written)")
    else:
        print("\nNormalization complete. Run 'python validate_dataset.py' next.")


if __name__ == "__main__":
    sys.exit(main())
