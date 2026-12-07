"""Copy this folder's .rpl replays into a BeamNG.tech user folder and start BeamNG.tech."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# BeamNG has trouble with spaces in -userpath, so keep this outside the repo path.
USER_FOLDER = Path(os.environ["LOCALAPPDATA"]) / "BeamNG" / "pitman-replays"


def find_beamng_home() -> Path:
    if os.getenv("BNG_HOME"):
        return Path(os.environ["BNG_HOME"])
    installs = [path for path in HERE.parent.parent.glob("BeamNG.tech.v*") if path.is_dir()]
    if len(installs) == 1:
        return installs[0]
    sys.exit("Set BNG_HOME to the BeamNG.tech install folder.")


def main() -> None:
    replays = sorted(HERE.glob("*.rpl"))
    if not replays:
        sys.exit(f"No .rpl files in {HERE}")
    target = USER_FOLDER / "current" / "replays"
    target.mkdir(parents=True, exist_ok=True)
    for replay in replays:
        shutil.copy2(replay, target / replay.name)
        print(f"Copied {replay.name} -> {target}")

    home = find_beamng_home()
    exe = home / "Bin64" / "BeamNG.tech.x64.exe"
    if not exe.is_file():
        sys.exit(f"BeamNG.tech not found at {exe}")
    subprocess.Popen([str(exe), "-nosteam", "-userpath", str(USER_FOLDER)], cwd=home)
    print("Starting BeamNG.tech: open the Replay panel from the pause menu to watch.")


if __name__ == "__main__":
    main()
