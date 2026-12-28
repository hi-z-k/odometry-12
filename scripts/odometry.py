import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", choices=("baseline", "bonus"))
    args = parser.parse_args()
    configs = Path(__file__).resolve().parents[1] / "configs"
    os.execlp(
        "ros2", "ros2", "launch", "rko_lio", "odometry.launch.py",
        f"config_file:={configs / (args.configuration + '.yaml')}",
        "lidar_topic:=/points_raw", "imu_topic:=/imu_raw",
        "base_frame:=velodyne", "lidar_frame:=velodyne", "imu_frame:=imu_link",
        "autodetect:=false", "rviz:=true",
        f"rviz_config_file:={configs / 'odometry.rviz'}",
        "use_sim_time:=true", "publish_local_map:=true",
    )


if __name__ == "__main__":
    main()
