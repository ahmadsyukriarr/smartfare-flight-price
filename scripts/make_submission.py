"""Build the code and data zips for PutraBLAST in submission/. Run: python scripts/make_submission.py"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission"
CODE = ["README.md", "requirements.txt", ".gitignore", "scripts", "tests", "dashboard", "notebooks",
        "outputs", "models", "data/processed"]  # data/processed is included so the dashboard runs from this zip
DATA = ["data/raw", "data/processed"]
KEEP = "E12-E6_oof.npz"  # step 6 "final" reads this one to build the dashboard range
SKIP = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
DATA_LIMIT_MB = 25


def files(names):
    for name in names:
        path = ROOT / name
        for f in [path] if path.is_file() else sorted(path.rglob("*")):
            if f.is_file() and not SKIP & set(f.parts) and (f.name == KEEP or not f.name.endswith("_oof.npz")):
                yield f


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for label, names in (("Code", CODE), ("Data", DATA)):
        target = OUT / f"CCS4600_MP_Group11_{label}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files(names):
                z.write(f, f.relative_to(ROOT))
        size = target.stat().st_size / 1e6
        print(f"{target.name}: {size:.1f} MB")
        if label == "Data" and size > DATA_LIMIT_MB:
            print(f"  Over {DATA_LIMIT_MB} MB: put a link in the README instead.")
    if "[add" in (ROOT / "README.md").read_text(encoding="utf-8"):
        print("README.md still has [add ...] placeholders. Fill them in, then run this again.")


if __name__ == "__main__":
    main()
