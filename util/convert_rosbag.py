#!/usr/bin/env python3
import argparse
import csv
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter
from rosidl_runtime_py.utilities import get_message


def quat_to_yaw(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", help="Path to rosbag folder (contains metadata.yaml)")
    ap.add_argument("--cmd-topic", default="/planner/command")
    ap.add_argument("--state-topic", default="/planner/vehicle_states")
    ap.add_argument("--vehicle-id", type=int, default=None, help="If set, only export this vehicle_id")
    ap.add_argument("--out-dir", default="data", help="Base directory for lab run output")  # NEW
    ap.add_argument("--time-from-zero", action="store_true")
    ap.add_argument("--max_cmd_age", type=float, default=0.1,
                    help="Drop samples if most recent command is older than this many seconds")
    args = ap.parse_args()

    if not os.path.isdir(args.bag) or not os.path.isfile(os.path.join(args.bag, "metadata.yaml")):
        raise SystemExit("Pass the bag *folder* that contains metadata.yaml")

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=args.bag, storage_id=""),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for t in (args.cmd_topic, args.state_topic):
        if t not in topic_types:
            raise SystemExit(f"Topic {t} not found. Available: {list(topic_types.keys())}")

    CmdType = get_message(topic_types[args.cmd_topic])
    StateListType = get_message(topic_types[args.state_topic])

    reader.set_filter(StorageFilter(topics=[args.cmd_topic, args.state_topic]))

    cmd_hist = {}
    rows = []
    t0 = None

    def bag_time_sec(t_ns):
        return float(t_ns) * 1e-9

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t_rec = bag_time_sec(t_ns)

        if topic == args.cmd_topic:
            msg = deserialize_message(data, CmdType)
            vid = int(getattr(msg, "vehicle_id", -1))
            if args.vehicle_id is not None and vid != args.vehicle_id:
                continue

            t_cmd = t_rec
            throttle = float(getattr(msg, "motor_throttle", 0.0))
            steer = float(getattr(msg, "steering_servo", 0.0))
            cmd_hist.setdefault(vid, []).append((t_cmd, throttle, steer))

        elif topic == args.state_topic:
            msg = deserialize_message(data, StateListType)
            if not hasattr(msg, "state_list"):
                continue

            for st in msg.state_list:
                vid = int(st.vehicle_id)
                if args.vehicle_id is not None and vid != args.vehicle_id:
                    continue

                t_state_abs = t_rec
                if t0 is None:
                    t0 = t_state_abs
                t_state = (t_state_abs - t0) if args.time_from_zero else t_state_abs

                hist = cmd_hist.get(vid, [])
                if not hist:
                    continue

                t_cmd, throttle, steer = None, None, None
                for (tc, th, stv) in reversed(hist):
                    if tc <= t_state_abs:
                        t_cmd, throttle, steer = tc, th, stv
                        break
                if t_cmd is None:
                    continue

                if (t_state_abs - t_cmd) > args.max_cmd_age:
                    continue

                x = float(st.pose.position.x)
                y = float(st.pose.position.y)
                yaw = quat_to_yaw(st.pose.orientation)
                vx = float(st.twist.linear.x)
                vy = float(st.twist.linear.y)
                v = math.sqrt(vx * vx + vy * vy)

                rows.append([t_state, vid, float(throttle), float(steer), x, y, v, yaw])

    if not rows:
        raise SystemExit("No rows extracted.")

    # ---------------------------
    # Keep longest contiguous segment
    # ---------------------------
    GAP_THRESH = 0.10
    T = np.array([r[0] for r in rows], dtype=np.float64)

    if len(T) >= 2:
        dT = np.diff(T)
        split_idx = np.where(dT > GAP_THRESH)[0] + 1
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx - 1, [len(T) - 1]))
        segments = list(zip(starts, ends))
        best = max(segments, key=lambda s: s[1] - s[0])
        rows = rows[best[0]:best[1] + 1]

    # ---------------------------
    # Estimate control frequency
    # ---------------------------
    T = np.array([r[0] for r in rows], dtype=np.float64)
    if len(T) < 2:
        raise SystemExit("Not enough samples to estimate control frequency.")

    dt_med = float(np.median(np.diff(T)))
    control_freq_hz = 1.0 / dt_med

    # ---------------------------
    # Create lab run folder
    # ---------------------------
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = Path(args.out_dir) / f"lab_{timestamp}"
    hydra_dir = Path(args.out_dir) / f"lab_{timestamp}/.hydra"
    run_dir.mkdir(parents=True, exist_ok=False)
    hydra_dir.mkdir(parents=True, exist_ok=False)

    npy_path = run_dir / "inputs_outputs.npy"
    csv_path = run_dir / "inputs_outputs.csv"
    cfg_path = run_dir / ".hydra/config.yaml"

    # Save data
    arr = np.array(rows, dtype=np.float64)
    np.save(npy_path, arr)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "agent id", "accel", "steering", "x", "y", "v", "yaw"])
        w.writerows(rows)

    # Write minimal run config
    run_cfg = {
        "experiment": {
            "control_freq_hz": int(round(control_freq_hz)),
            "simulation_freq_hz": None,
        },
        "data": {
            "source": "lab",
            "bag_path": os.path.abspath(args.bag),
            "vehicle_id": args.vehicle_id,
            "cmd_topic": args.cmd_topic,
            "state_topic": args.state_topic,
        },
    }

    with open(cfg_path, "w") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)

    print(f"[INFO] Lab run written to {run_dir}")
    print(f"[INFO] Samples: {len(rows)}")
    print(f"[INFO] Estimated control_freq_hz ≈ {control_freq_hz:.2f}")


if __name__ == "__main__":
    main()