#!/usr/bin/env python3
"""Build the one kernel cell a Colab clip node runs: write setup.sh and its helpers onto
the VM, run setup.sh, then keep the cell running for as long as ComfyUI does. Colab
reclaims a session whose kernel sits idle, even while a background process works.

usage: make_cell.py OUT.py   (reads HF_TOKEN_FILE and TS_AUTHKEY_FILE from the environment)
"""
import base64, os, sys

here = os.path.dirname(os.path.abspath(__file__))
files = {f: base64.b64encode(open(os.path.join(here, f), "rb").read()).decode()
         for f in ("setup.sh", "fetch_models.py", "delete_file.py")}
env = {"HF_TOKEN": open(os.path.expanduser(os.environ["HF_TOKEN_FILE"])).read().strip(),
       "TS_AUTHKEY": open(os.path.expanduser(os.environ["TS_AUTHKEY_FILE"])).read().strip()}
src = f'''import base64, os, subprocess, time
os.makedirs("/content/clipnode-setup", exist_ok=True)
for f, b in {files!r}.items():
    open("/content/clipnode-setup/" + f, "wb").write(base64.b64decode(b))
e = dict(os.environ); e.update({env!r})
p = subprocess.run(["bash", "/content/clipnode-setup/setup.sh"], env=e, stdin=subprocess.DEVNULL,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(p.stdout, flush=True)
if p.returncode != 0:
    print("STOP: setup exited", p.returncode, flush=True)
else:
    n = 0
    while subprocess.run(["pgrep", "-f", "main.py --listen"], capture_output=True).returncode == 0:
        time.sleep(60); n += 1
        if n % 30 == 0:
            print("heartbeat:", n, "min, ComfyUI alive", flush=True)
    print("STOP: ComfyUI exited", flush=True)
'''
old = os.umask(0o077)
open(sys.argv[1], "w").write(src)
os.umask(old)
