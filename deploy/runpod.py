"""Start and stop the AgriSense demo on Runpod. Standard library only.

    set RUNPOD_API_KEY, then:
    python deploy/runpod.py up [hours]   start a GPU pod, print the public link (auto-off after 24 h)
    python deploy/runpod.py status       link, state, balance
    python deploy/runpod.py logs         last container log lines
    python deploy/runpod.py down         delete the pod (the volume with models stays)
"""

import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
NAME = "agrisense-demo"
VOLUME = {"name": NAME, "size": 25, "dataCenter": "EU-RO-1"}
MAX_PRICE = 0.80  # $/h; the cheapest GPU in stock is tried first
MIN_GPU_GB = 16
REPO = "https://github.com/armanbolatov/agrisense.git"
START = (
    "apt-get update -qq; apt-get install -y -qq git ca-certificates >/dev/null; cd /workspace; "
    f"[ -d agrisense ] || git clone -q {REPO} agrisense; "
    "until [ -f agrisense/deploy/setup.sh ]; do sleep 3; done; exec bash agrisense/deploy/setup.sh"
)


def http(method, url, body=None, headers=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"content-type": "application/json",
                                             "user-agent": "agrisense-deploy", **(headers or {})}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def api(method, path, body=None, ok_only=True):
    key = os.environ.get("RUNPOD_API_KEY") or sys.exit("Set RUNPOD_API_KEY first")
    code, data = http(method, API + path, body, {"authorization": f"Bearer {key}"})
    if ok_only and code >= 300:
        sys.exit(f"{method} {path} -> {code}: {data}")
    return data if ok_only else (code, data)


def find_pods():
    return [p for p in api("GET", "/pods")["pods"] if p["name"] == NAME]


def link(pod):
    return f"https://{pod['id']}-8000.proxy.runpod.net"


def is_up(pod):
    """App answers and both models are loaded. Asked from inside the pod: a web filter on this computer may block the public link."""
    code, data = api("POST", f"/pods/{pod['id']}/exec", {
        "command": ["bash", "-c", "test -f /tmp/agrisense-ready && curl -sf -o /dev/null localhost:8000/api/presets"]}, ok_only=False)
    return code == 200 and data["exitCode"] == 0


def volume():
    for v in api("GET", "/network-volumes")["networkVolumes"]:
        if v["name"] == VOLUME["name"]:
            return v
    print(f"Creating network volume {VOLUME}")
    return api("POST", "/network-volumes", VOLUME)


def candidates(dc):
    price = {g["id"]: g["price"]["secure"] for g in api("GET", "/catalog/gpus")["gpus"]
             if g["secure"] and g["manufacturer"] == "NVIDIA" and g["memory"] >= MIN_GPU_GB}
    dcs = api("GET", "/catalog/datacenters?include=GPU_AVAILABILITY")["dataCenters"]
    stock = next(d for d in dcs if d["id"] == dc)["gpuAvailability"]
    found = [(price[g["id"]], g["id"]) for g in stock
             if 0 < price.get(g["id"], 0) <= MAX_PRICE and g["availability"] not in ("NONE", "UNAVAILABLE")]
    return sorted(found)


def up(hours=24.0):
    for old in find_pods():
        if old["status"] not in ("EXITED", "ERROR", "TERMINATED"):
            print("Already started:")
            return status()
        api("DELETE", f"/pods/{old['id']}")  # stopped by the auto-off timer; nothing is stored on it
    vol = volume()
    stop_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=hours)
    pod = None
    for price, gpu in candidates(VOLUME["dataCenter"]):
        code, data = api("POST", "/pods", {
            "name": NAME, "image": "ubuntu:24.04", "cmd": ["bash", "-c", START],
            "cloud": "SECURE", "dataCenterIds": [VOLUME["dataCenter"]],
            "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"},
            "disk": 30, "ports": ["8000/http"],
            "mounts": {"network": [{"volumeId": vol["id"], "path": "/workspace"}]},
            "stopAt": stop_at.isoformat(timespec="seconds"),
        }, ok_only=False)
        if code < 300:
            pod = data
            print(f"{gpu}, ${price}/h, auto-off at {stop_at:%Y-%m-%d %H:%M} UTC, pod {pod['id']}")
            break
        print(f"{gpu}: {code} {data}")
    if not pod:
        sys.exit("No GPU available right now, try again in a few minutes")
    print("Waiting for the app and models (2-4 minutes; about 10 on the very first start)...")
    deadline = time.time() + 1800
    while time.time() < deadline:
        if is_up(pod):
            return print("READY:", link(pod))
        time.sleep(5)
    sys.exit("Not ready after 30 min, see: python deploy/runpod.py logs")


def status():
    for p in find_pods():
        print(p["id"], p["status"], "app is up" if is_up(p) else "app is NOT up", link(p))
    print("Balance: $%.2f" % api("GET", "/billing/balance")["balanceAmount"])


def logs():
    """The log endpoint is an endless event stream: print what arrives, stop after 5 quiet seconds."""
    for p in find_pods():
        req = urllib.request.Request(f"{API}/pods/{p['id']}/logs", headers={
            "authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "user-agent": "agrisense-deploy"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                for line in r:
                    if line.startswith(b"data:"):
                        print(line[5:].decode(errors="replace").strip())
        except TimeoutError:
            pass


def down():
    for p in find_pods():
        api("DELETE", f"/pods/{p['id']}")
        print("Deleted pod", p["id"])
    print("Pods left:", len(find_pods()))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["help"]
    commands = {"up": up, "status": status, "logs": logs, "down": down}
    if cmd not in commands:
        sys.exit(__doc__)
    commands[cmd](*map(float, args))
