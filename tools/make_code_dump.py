"""Concatenate project source files into code_dump.txt for submission."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("orca_ai", "triage_eval", "tests", "tools")
EXTRA = ("pytest.ini", "requirements.txt")


def main() -> None:
    """Write code_dump.txt with ===== path ===== headers."""
    files: list[Path] = []
    for name in EXTRA:
        p = ROOT / name
        if p.exists():
            files.append(p)
    for d in DIRS:
        files.extend(sorted((ROOT / d).rglob("*.py")))

    out_path = ROOT / "code_dump.txt"
    with out_path.open("w", encoding="utf-8") as out:
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            out.write(f"===== {rel} =====\n")
            out.write(path.read_text(encoding="utf-8"))
            if not path.read_text(encoding="utf-8").endswith("\n"):
                out.write("\n")
            out.write("\n")
    print(f"Wrote {len(files)} files to {out_path}")


if __name__ == "__main__":
    main()
