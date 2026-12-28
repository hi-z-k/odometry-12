import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bag", type=Path)
    args = parser.parse_args()
    if not (args.bag / "metadata.yaml").is_file():
        parser.error("Expected a converted ROS 2 bag directory")
    os.execlp(
        "ros2", "ros2", "bag", "play", str(args.bag.resolve()),
        "--clock", "100", "--delay", "3", "--rate", "0.75",
    )


if __name__ == "__main__":
    main()
