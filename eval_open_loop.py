"""Open-loop policy evaluation: replay recorded demos, compare predicted action
chunks to ground-truth, dump a .npz per (variant, num_steps).

Usage:
    python eval_open_loop.py \
        --episodes episode_specs.json \
        --task_description "fold shirt" \
        --port 8777 \
        --variant_name baseline \
        --num_steps 10 \
        --stride 50 \
        --out /workspace/open_loop/baseline_10.npz

"episode_specs.json" is a list of {hdf5: <path>, task_description: <str>,
max_steps: <int or null>}. We read each demo, extract one observation every
`stride` timesteps, send it to the running deploy server, and record the
predicted chunk alongside the ground-truth chunk starting at that timestep.

The downstream aggregator script reads all the .npz files and emits the
metrics table. No metrics are computed here — we just collect raw
(predicted, ground_truth) pairs so any future metric can be added without
re-running the policy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import requests

# ALOHA preprocessing constants (cosmos_policy/experiments/robot/aloha/aloha_utils.py)
ALOHA_PREPROCESS_SIZE = 256
ACTION_DIM = 14
CHUNK_SIZE = 50  # matches deploy server config


def _load_video_frames(mp4_path: str) -> np.ndarray:
    """Decode an MP4 to a uint8 (T, H, W, 3) numpy array, resized to 256x256."""
    import imageio.v3 as iio
    from PIL import Image

    frames = []
    for frame in iio.imiter(mp4_path):  # generator → memory-friendly
        if frame.shape[:2] != (ALOHA_PREPROCESS_SIZE, ALOHA_PREPROCESS_SIZE):
            frame = np.array(
                Image.fromarray(frame).resize(
                    (ALOHA_PREPROCESS_SIZE, ALOHA_PREPROCESS_SIZE),
                    resample=Image.BICUBIC,
                )
            )
        frames.append(frame)
    return np.stack(frames, axis=0).astype(np.uint8)


def _decode_action_chunk(actions_field) -> np.ndarray:
    """Decode the server's `actions` response into a (T, 14) float32 array.

    The deploy server uses json_numpy.patch() so each action in the list is
    encoded as {"__numpy__": "<base64>", "dtype": "<f8", "shape": [14]}.
    We decode each entry manually to avoid an extra json_numpy dependency
    in the eval client (which runs in a slim no-project uv env).
    """
    import base64

    if isinstance(actions_field, dict) and "encoded" in actions_field:
        # Double-encoded fallback path (deploy.py "encoded" branch).
        return np.asarray(json.loads(actions_field["encoded"]), dtype=np.float32)

    out = []
    for item in actions_field:
        if isinstance(item, dict) and "__numpy__" in item:
            raw = base64.b64decode(item["__numpy__"])
            arr = np.frombuffer(raw, dtype=np.dtype(item["dtype"])).reshape(item["shape"])
            out.append(arr.astype(np.float32, copy=False))
        else:
            out.append(np.asarray(item, dtype=np.float32))
    return np.stack(out, axis=0)


def _post_observation(
    url: str,
    primary_image: np.ndarray,
    left_wrist_image: np.ndarray,
    right_wrist_image: np.ndarray,
    proprio: np.ndarray,
    task_description: str,
    timeout: float = 600.0,
) -> Tuple[np.ndarray, float]:
    """Send one observation to /act and return (predicted_chunk, server_call_seconds)."""
    payload = {
        "primary_image": primary_image.tolist(),
        "left_wrist_image": left_wrist_image.tolist(),
        "right_wrist_image": right_wrist_image.tolist(),
        "proprio": proprio.astype(np.float32).tolist(),
        "task_description": task_description,
    }
    t0 = time.time()
    r = requests.post(url, json=payload, timeout=timeout)
    elapsed = time.time() - t0
    if r.status_code != 200:
        raise RuntimeError(f"server returned {r.status_code}: {r.text[:200]}")
    body = r.json()
    arr = _decode_action_chunk(body["actions"])
    return arr, elapsed


def _gt_chunk(actions: np.ndarray, t: int, chunk_size: int) -> np.ndarray:
    """Slice the recorded chunk starting at t, pad with the final action if short."""
    end = min(t + chunk_size, actions.shape[0])
    out = actions[t:end]
    if out.shape[0] < chunk_size:
        pad = np.tile(out[-1:], (chunk_size - out.shape[0], 1))
        out = np.concatenate([out, pad], axis=0)
    return out


def run_eval(args) -> None:
    with open(args.episodes) as f:
        specs = json.load(f)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"http://{args.host}:{args.port}/act"

    all_pred: List[np.ndarray] = []   # (N, 50, 14)
    all_gt: List[np.ndarray] = []     # (N, 50, 14)
    all_meta: List[Dict[str, Any]] = []
    all_server_s: List[float] = []

    n_total = 0
    for spec in specs:
        hdf5_path = spec["hdf5"]
        task_desc = spec["task_description"]
        max_steps = spec.get("max_steps")
        print(f"[eval] {hdf5_path} (task={task_desc!r})", flush=True)

        with h5py.File(hdf5_path, "r") as f:
            actions = f["action"][:]
            proprio = f["observations/qpos"][:]
            video_dir = os.path.dirname(hdf5_path)
            cam_high_rel = f["observations/video_paths/cam_high"][()].decode()
            cam_lw_rel = f["observations/video_paths/cam_left_wrist"][()].decode()
            cam_rw_rel = f["observations/video_paths/cam_right_wrist"][()].decode()
        episode_len = actions.shape[0]
        if max_steps is not None:
            episode_len = min(episode_len, max_steps)
        actions = actions[:episode_len]
        proprio = proprio[:episode_len]

        # Decode videos — keep them in memory for the whole episode. With
        # 256x256x3xT and T<=1500 it's about 0.3 GB max, fine.
        cam_high_frames = _load_video_frames(os.path.join(video_dir, cam_high_rel))[:episode_len]
        cam_lw_frames = _load_video_frames(os.path.join(video_dir, cam_lw_rel))[:episode_len]
        cam_rw_frames = _load_video_frames(os.path.join(video_dir, cam_rw_rel))[:episode_len]

        # Sample timesteps where we'll query the policy.
        timesteps = list(range(0, episode_len, args.stride))
        # The last chunk is mostly padding; drop the very last few sample points so
        # most of the prediction is real ground-truth.
        timesteps = [t for t in timesteps if t + 16 < episode_len]
        if args.max_samples_per_episode > 0:
            timesteps = timesteps[: args.max_samples_per_episode]

        for t in timesteps:
            try:
                pred, server_s = _post_observation(
                    url,
                    primary_image=cam_high_frames[t],
                    left_wrist_image=cam_lw_frames[t],
                    right_wrist_image=cam_rw_frames[t],
                    proprio=proprio[t],
                    task_description=task_desc,
                )
            except Exception as e:
                print(f"  ! step {t}: {e}", flush=True)
                continue
            gt = _gt_chunk(actions, t, CHUNK_SIZE)
            all_pred.append(pred)
            all_gt.append(gt)
            all_server_s.append(server_s)
            all_meta.append({
                "episode": hdf5_path,
                "task": task_desc,
                "t": t,
                "episode_len": episode_len,
            })
            n_total += 1
            if n_total % 10 == 0:
                print(f"  [{n_total}] last_server={server_s:.3f}s", flush=True)

    if not all_pred:
        print("[eval] NO SAMPLES collected!", flush=True)
        sys.exit(1)

    pred_arr = np.stack(all_pred, axis=0)  # (N, 50, 14)
    gt_arr = np.stack(all_gt, axis=0)
    server_s_arr = np.asarray(all_server_s, dtype=np.float32)

    np.savez_compressed(
        out_path,
        pred=pred_arr,
        gt=gt_arr,
        server_seconds=server_s_arr,
        meta=np.array(all_meta, dtype=object),
        variant=args.variant_name,
        num_steps=args.num_steps,
    )
    print(
        f"[eval] saved {pred_arr.shape[0]} samples to {out_path}  "
        f"(server mean={server_s_arr.mean():.3f}s)",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True, help="JSON file of episode specs")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8777)
    p.add_argument("--variant_name", required=True)
    p.add_argument("--num_steps", type=int, required=True)
    p.add_argument("--stride", type=int, default=50)
    p.add_argument("--max_samples_per_episode", type=int, default=20)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
