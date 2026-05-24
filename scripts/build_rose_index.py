"""Build a JSON index for the ROSE-Dataset triplets.

The on-disk layout is:
    <root>/EnvN/EnvN_Edited/<clip>.mp4
    <root>/EnvN/EnvN_Masked/<clip>.mp4
    <root>/EnvN/EnvN_Unedited/<clip>.mp4

The training script (``train.py``) expects a JSON list of dicts:
    [
      {"edited": ".../EnvN_Edited/clip.mp4",
       "masked": ".../EnvN_Masked/clip.mp4",
       "unedited": ".../EnvN_Unedited/clip.mp4",
       "text": ""},
      ...
    ]

Usage:
    python scripts/build_rose_index.py \
        --root /data8-hdd/zliao/data/ROSE-Dataset \
        --out  /data8-hdd/zliao/data/ROSE-Dataset/video_dataset_index.json
"""
import argparse
import json
import os


def discover(root):
    entries = []
    for env in sorted(os.listdir(root)):
        env_dir = os.path.join(root, env)
        if not os.path.isdir(env_dir) or not env.startswith("Env"):
            continue
        edited_dir = os.path.join(env_dir, f"{env}_Edited")
        masked_dir = os.path.join(env_dir, f"{env}_Masked")
        unedited_dir = os.path.join(env_dir, f"{env}_Unedited")
        if not all(os.path.isdir(d) for d in (edited_dir, masked_dir, unedited_dir)):
            continue
        for clip in sorted(os.listdir(unedited_dir)):
            if not clip.lower().endswith(".mp4"):
                continue
            edited = os.path.join(edited_dir, clip)
            masked = os.path.join(masked_dir, clip)
            unedited = os.path.join(unedited_dir, clip)
            if os.path.exists(edited) and os.path.exists(masked):
                entries.append({
                    "edited": edited,
                    "masked": masked,
                    "unedited": unedited,
                    "text": "",
                })
    return entries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="ROSE-Dataset root path")
    p.add_argument("--out", required=True, help="output JSON path")
    args = p.parse_args()

    entries = discover(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"Wrote {len(entries)} triplets to {args.out}")


if __name__ == "__main__":
    main()
