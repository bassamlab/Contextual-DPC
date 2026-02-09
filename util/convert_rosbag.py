#!/usr/bin/env python3
import argparse
import csv
import math
import os

import numpy as np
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
    ap.add_argument("--csv", default="lab_run.csv")
    ap.add_argument("--npy", default="lab_run.npy")
    ap.add_argument("--time-from-zero", action="store_true")
    ap.add_argument("--max_cmd_age", type=float, default=0.1,
                    help="Drop samples if most recent command is older than this many seconds")
    args = ap.parse_args()

    if not os.path.isdir(args.bag) or not os.path.isfile(os.path.join(args.bag, "metadata.yaml")):
        raise SystemExit("Pass the bag *folder* that contains metadata.yaml")

    reader = SequentialReader()
    reader.open(StorageOptions(uri=args.bag, storage_id=""),
                ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for t in (args.cmd_topic, args.state_topic):
        if t not in topic_types:
            raise SystemExit(f"Topic {t} not found. Available: {list(topic_types.keys())}")

    CmdType = get_message(topic_types[args.cmd_topic])
    StateListType = get_message(topic_types[args.state_topic])

    # Read BOTH topics (we’ll do a single pass and store per-vehicle command timeline)
    reader.set_filter(StorageFilter(topics=[args.cmd_topic, args.state_topic]))

    # Per-vehicle command history: vid -> list of (t, throttle, steer)
    cmd_hist = {}

    # Output rows
    rows = []
    t0 = None

    def bag_time_sec(t_ns):  # recorded time
        return float(t_ns) * 1e-9

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t_rec = bag_time_sec(t_ns)

        if topic == args.cmd_topic:
            msg = deserialize_message(data, CmdType)
            vid = int(getattr(msg, "vehicle_id", -1))
            if args.vehicle_id is not None and vid != args.vehicle_id:
                continue

            # Prefer a non-zero stamp if your msg has one; otherwise use bag record time
            # Many setups leave header.stamp = 0, so bag time is safest.
            # if msg.header.stamp.sec != 0:
            #    t_cmd = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            # else:
            #    t_cmd = t_rec
            t_cmd = t_rec

            # Only DIRECT (type==1) in your sample; still keep generic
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

                # Prefer state header stamp if non-zero; else bag time
                # if st.header.stamp.sec != 0:
                #    t_state_abs = float(st.header.stamp.sec) + float(st.header.stamp.nanosec) * 1e-9
                # else:
                #    t_state_abs = t_rec
                t_state_abs = t_rec

                if t0 is None:
                    t0 = t_state_abs
                t_state = (t_state_abs - t0) if args.time_from_zero else t_state_abs

                # Find most recent command <= this state time
                hist = cmd_hist.get(vid, [])
                if not hist:
                    continue

                # Since we read sequentially, hist is time-ordered; last one is usually best candidate
                # But state timestamps may not match bag record times perfectly; do a safe scan from end.
                t_cmd, throttle, steer = None, None, None
                for (tc, th, stv) in reversed(hist):
                    if tc <= t_state_abs:
                        t_cmd, throttle, steer = tc, th, stv
                        break
                if t_cmd is None:
                    # No command available yet for this state
                    print(
                        f"[WARN] No command found before state time "
                        f"(vehicle_id={vid}, t_state={t_state_abs:.3f}s). "
                        f"Skipping state sample."
                    )
                    continue

                age = t_state_abs - t_cmd
                if age > args.max_cmd_age:
                    print(
                        f"[WARN] Command too old for state sample "
                        f"(vehicle_id={vid}, t_state={t_state_abs:.3f}s, "
                        f"t_cmd={t_cmd:.3f}s, age={age:.3f}s > max_cmd_age={args.max_cmd_age:.3f}s). "
                        f"Skipping sample."
                    )
                    continue

                # Outputs
                x = float(st.pose.position.x)
                y = float(st.pose.position.y)
                yaw = quat_to_yaw(st.pose.orientation)
                vx = float(st.twist.linear.x)
                vy = float(st.twist.linear.y)
                v = math.sqrt(vx * vx + vy * vy)

                # "accel" column will store planner longitudinal command (throttle) to match sim schema
                accel_like = float(throttle)
                steering_like = float(steer)

                rows.append([t_state, vid, accel_like, steering_like, x, y, v, yaw])

    if not rows:
        raise SystemExit("No rows extracted. Check topics, vehicle-id, and that commands occur before states.")

    # ---------------------------
    # Keep longest contiguous segment (no large gaps)
    # ---------------------------
    GAP_THRESH = 0.10  # seconds

    T = np.array([r[0] for r in rows], dtype=np.float64)

    if len(T) >= 2:
        dT = np.diff(T)

        # indices where a new segment starts
        split_idx = np.where(dT > GAP_THRESH)[0] + 1

        # build segments as (start, end)
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx - 1, [len(T) - 1]))

        segments = [(s, e) for s, e in zip(starts, ends)]

        # find longest segment
        lengths = [(e - s + 1) for (s, e) in segments]
        best_idx = int(np.argmax(lengths))
        best_start, best_end = segments[best_idx]

        print(
            f"[INFO] Found {len(segments)} contiguous segment(s). "
            f"Keeping longest: indices {best_start}–{best_end} "
            f"({best_end - best_start + 1} samples, "
            f"duration {T[best_end] - T[best_start]:.3f}s)."
        )

        # keep only that segment
        rows = rows[best_start:best_end + 1]

    else:
        print("[WARN] Not enough samples to segment time series.")

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "agent id", "accel", "steering", "x", "y", "v", "yaw"])
        w.writerows(rows)

    arr = np.array(rows, dtype=np.float64)
    np.save(args.npy, arr)

    print(f"Saved {len(rows)} samples -> {args.csv} and {args.npy}")
    print("Note: 'accel' column contains planner motor_throttle (command), not measured acceleration.")


if __name__ == "__main__":
    main()
