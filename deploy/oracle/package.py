"""Create the deployment tarball from the local application and its demo data."""
import hashlib
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "src/serve/frontend"
OUTPUT = ROOT / "tmp/structure-studio-oracle.tar.gz"


def main():
    files = [
        "src/__init__.py", "src/data/__init__.py", "src/data/pdb_to_graph.py",
        "src/eval/__init__.py", "src/eval/eval_paper_reference.py",
        "src/generate/__init__.py", "src/generate/score.py", "src/serve/__init__.py",
        "src/serve/app.py", "src/serve/pretrained.py", "src/serve/structure_files.py",
        "checkpoints/pretrained/workspace.pt",
        "data/raw/1ubq.pdb", "data/raw/1crn.pdb", "data/raw/1vii.pdb",
    ]
    for pattern in ("*.html", "*.css", "*.js", "assets/*.webp", "assets/1ubi.pdb", "assets/1ubq-trace.json",
                    "assets/1ubq-ribbon.json", "assets/3dmol/*",
                    "assets/ProteinSolver-LICENSE.txt", "assets/validation/1ubq/report.json"):
        files.extend(p.relative_to(ROOT).as_posix() for p in sorted(WEB.glob(pattern)))
    OUTPUT.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        with tarfile.open(name, "w:gz") as archive:
            for support in ("Dockerfile", "compose.yaml", "compose.ip.yaml", "Caddyfile.ip",
                            "sites/proteinsolver.caddy", "start.sh", "check_site.py"):
                archive.add(ROOT / "deploy/oracle" / support, arcname=support)
            for path in files:
                archive.add(ROOT / path, arcname=path)
        name.replace(OUTPUT)
    finally:
        name.unlink(missing_ok=True)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    checksum = OUTPUT.with_suffix(".gz.sha256")
    checksum.write_text(f"{digest}  {OUTPUT.name}\n", encoding="ascii", newline="\n")
    print(OUTPUT)
    print(checksum)


if __name__ == "__main__":
    main()
