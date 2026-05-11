"""Send 1 warm-up + 5 timed /act requests and emit a JSON summary.

Used by benchmark_latency.sh. The bash script also greps the *server* log for
`Action query time = X.XXX sec` and treats that — not the HTTP wall-clock here —
as the comparable denoising latency, since this side includes JSON
serialization, network transfer, and numpy<->list conversion that vary with
payload size and dwarf the actual denoising for low step counts.
"""
import json
import os
import sys
import time

import numpy as np
import requests

STEPS = int(sys.argv[1])
PORT = int(sys.argv[2])
URL = f"http://127.0.0.1:{PORT}/act"
N_CALLS = int(os.environ.get("N_CALLS_FOR_CLIENT", "5"))

# Match the real ALOHA preprocessing pipeline (aloha_utils.resize_image_for_preprocessing
# resizes every camera frame to 256x256 before it ever hits the server).
IMG_H, IMG_W = 256, 256

# Server treats the POST body itself as the observation (deploy.py: `observation = payload`),
# so keys must be at the top level and named exactly `primary_image` / `left_wrist_image` /
# `right_wrist_image` / `proprio` / `task_description`.
payload = {
    "primary_image":     np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8).tolist(),
    "left_wrist_image":  np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8).tolist(),
    "right_wrist_image": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8).tolist(),
    "proprio":           np.zeros(14, dtype=np.float32).tolist(),
    # Must exactly match a key in aloha_t5_embeddings.pkl, otherwise the server
    # will try to load T5-11B (~45 GB download) to compute the embedding.
    # Cached keys: 'fold shirt', 'put candies in bowl', 'put candy in bag',
    # 'put purple eggplant on plate', 'put brown chicken wing on plate',
    # 'pick up the cube and place it in the bowl'.
    "task_description":  "fold shirt",
}

print(f"[denoising_steps={STEPS}] Warmup call ...", flush=True)
t0 = time.time()
r = requests.post(URL, json=payload, timeout=600)
warmup_ms = (time.time() - t0) * 1000
print(f"  Warmup: {warmup_ms:.0f} ms  |  HTTP {r.status_code}", flush=True)

if r.status_code != 200:
    print(f"  ERROR: {r.text[:400]}", flush=True)
    sys.exit(1)

times = []
for i in range(N_CALLS):
    t0 = time.time()
    r = requests.post(URL, json=payload, timeout=600)
    ms = (time.time() - t0) * 1000
    if r.status_code != 200:
        print(f"  Call {i+1}: HTTP {r.status_code}  |  {r.text[:200]}", flush=True)
        sys.exit(1)
    times.append(ms)
    print(f"  Call {i+1}: {ms:.0f} ms (HTTP wall-clock)", flush=True)

avg = float(np.mean(times))
mn = float(np.min(times))
mx = float(np.max(times))

print()
print(f"  HTTP wall-clock summary (denoising_steps={STEPS}):")
print(f"    avg={avg:.0f} ms  min={mn:.0f} ms  max={mx:.0f} ms")
print(f"  NOTE: server-side `Action query time` (parsed by the bash script)")
print(f"        is the comparable denoising figure.")

result = {
    "denoising_steps": STEPS,
    "warmup_ms": round(warmup_ms, 1),
    "avg_ms": round(avg, 1),
    "min_ms": round(mn, 1),
    "max_ms": round(mx, 1),
    "raw_ms": [round(t, 1) for t in times],
}
print("JSON_RESULT:" + json.dumps(result))
