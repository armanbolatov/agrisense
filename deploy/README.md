# Public demo on Runpod

One command rents a GPU, starts AgriSense and prints a public HTTPS link.
Everything heavy (Python packages, SAM weights, chat model) is kept on a network volume
called `agrisense-demo`: the first start takes about 10 minutes, later ones 2-4.

Needs Python 3.11+ (standard library only) and a Runpod API key:

```bash
export RUNPOD_API_KEY=...          # PowerShell: $env:RUNPOD_API_KEY = "..."

python deploy/runpod.py up         # start, print the link; turns itself off after 24 h
python deploy/runpod.py up 72      # same, but turns itself off after 72 h
python deploy/runpod.py status     # link, state, remaining balance
python deploy/runpod.py logs       # container log
python deploy/runpod.py down       # delete the GPU pod, keep the volume
```

Before sending the link, open it and try a Quick Region, Satellite Preview, NDVI,
SAM Load Area plus a click on the map, and a chat question.

## Cost

- GPU: the cheapest one in stock in EU-RO-1 is taken. The price is printed on start:
  $0.24/h for an RTX 2000 Ada, up to $0.80/h if only bigger cards are free (December 2026).
- Volume: 25 GB at $0.09/GB, about $2.25 a month, charged even when nothing is running.
  To stop paying completely, run `down` and delete `agrisense-demo` in the console under Storage.
  The next `up` then installs everything again.

## Good to know

- The link contains the pod ID: it survives app restarts but changes after `down` and `up`.
- Corporate web filters (FortiClient, for example) may block `proxy.runpod.net` links. If the
  link shows a certificate error, try it from a phone on mobile data.
- There is no login. Anyone with the link can use the app.
- The app holds one SAM image and one chat history for everybody. If two people use SAM at
  once, the second "SAM Load Area" replaces the first person's image.
- A new volume gets the code from the `main` branch on GitHub. An existing volume keeps the
  code it has; to update it, run `git fetch && git reset --hard origin/main` in
  `/workspace/agrisense` on the pod, then `down` and `up`.
