"""Build the archive that is meant for the public: python3 tools/make_public_export.py [output directory]

Copies the files of the inventory below, stops if one of them contains a private path or a token, and writes
lagrank-<version>-source.zip with SHA256SUMS inside. Everything that is not in the inventory stays out: hand-over notes,
review correspondence, instructions for AI tools, check logs, built packages, scratch files."""
import hashlib, pathlib, re, sys, zipfile

root = pathlib.Path(__file__).resolve().parents[1]
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
version = re.search(r'^version = "([^"]+)"', (root / "python/pyproject.toml").read_text(), re.M).group(1)
INVENTORY = ["README.md", "LICENSE", "CITATION.cff", "docs/lagrank-guide.pdf", "docs/lagrank-guide.tex", "docs/example_output.txt",
             "docs/example_output_ers.txt", "docs/tables", "docs/theory", "lean", "python/LICENSE", "python/MANIFEST.in", "python/README.md",
             "python/pyproject.toml", "python/src", "python/tests", "r/lagrank", "replication", "tools"]
SKIP = re.compile(r"(^|/)(__pycache__|\.pytest_cache|\.lake|build|dist|scratch|work|[^/]*\.egg-info)(/|$)|\.(pyc|aux|log|out|toc)$|cran-comments\.md$")
PRIVATE = re.compile(rb"/home/claude|/mnt/user-data|/root/|[A-Z]:\\\\?(Users|Projects|Programs)|pypi-[A-Za-z0-9_-]{20}|gh[pousr]_[A-Za-z0-9]{20}")
TEXT = {".md", ".tex", ".py", ".r", ".rd", ".lean", ".toml", ".json", ".cff", ".sh", ".c", ".txt", ".csv", ""}

files = []
for item in INVENTORY:
    p = root / item
    if not p.exists():
        sys.exit(f"missing: {item}")
    files += [p] if p.is_file() else [f for f in sorted(p.rglob("*")) if f.is_file()]
files = [f for f in files if not SKIP.search(f.relative_to(root).as_posix())]
bad = [f.relative_to(root).as_posix() for f in files if f != pathlib.Path(__file__).resolve() and f.suffix.lower() in TEXT and PRIVATE.search(f.read_bytes())]
if bad:
    sys.exit("private paths or tokens in: " + ", ".join(bad))
for need in ("lean/atlas/LICENSE", "lean/atlas/NOTICE.md"):
    if root / need not in files:
        sys.exit(f"the third-party notice {need} must be in the archive")
top = f"lagrank-{version}"
with zipfile.ZipFile(out / f"{top}-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    sums = []
    for f in files:
        rel, data = f.relative_to(root).as_posix(), f.read_bytes()
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
        z.writestr(f"{top}/{rel}", data)
    z.writestr(f"{top}/SHA256SUMS", "\n".join(sums) + "\n")
print(f"{len(files)} files -> {out / (top + '-source.zip')}")
