"""Build src/cpp/vj_scan.cpp into a ctypes-loadable shared library."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "cpp" / "vj_scan.cpp"
OUTPUT = ROOT / "src" / "cpp" / ("vj_scan.dll" if sys.platform == "win32" else "vj_scan.so")


def main():
    compiler = shutil.which("g++")
    if compiler is None:
        raise SystemExit("g++ not found on PATH; install MinGW/MSVC or run from a shell where g++ is available")
    command = [compiler, "-O3", "-march=native", "-fopenmp", "-shared"]
    if sys.platform == "win32":
        command.append("-static")
    else:
        command.extend(["-static-libgcc", "-static-libstdc++"])
    command.extend(["-o", str(OUTPUT), str(SOURCE)])
    print(" ".join(command))
    subprocess.run(command, check=True)
    print(f"built {OUTPUT}")


if __name__ == "__main__":
    main()
