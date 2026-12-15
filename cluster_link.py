"""Maintain the DS-Agent SSH master from the user's startup context."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

APP = Path(__file__).resolve().parent
HOST = os.environ.get("DSAGENT_HOST", "compute")
SOCKET = Path(os.environ.get("DSAGENT_SOCKET", APP / ".compute.sock"))
SSH = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=10", "-S", str(SOCKET)]


def main():
    os.umask(0o077)
    with (SOCKET.with_suffix(".link.lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        delay = 3
        while True:
            try:
                check = subprocess.run(SSH + ["-O", "check", HOST], timeout=5,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if check.returncode == 0:
                    delay = 3
                    time.sleep(5)
                    continue
                # Foreground master. When the link drops, ssh exits and the loop reconnects.
                result = subprocess.run(SSH + ["-oServerAliveInterval=15", "-oServerAliveCountMax=3",
                                               "-oControlPersist=no", "-M", "-N", HOST])
                print(f"SSH master exited ({result.returncode}); reconnecting", flush=True)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"SSH control connection: {exc}", flush=True)
            time.sleep(delay)
            delay = min(30, delay * 2)


if __name__ == "__main__":
    if sys.argv[1:] == ["--start"]:
        with (APP / "link.log").open("a") as log:
            subprocess.Popen([sys.executable, "-u", __file__], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    else:
        main()
