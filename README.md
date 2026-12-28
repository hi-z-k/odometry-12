# Odometry – Combination 12

RKO-LIO on Leg-KILO Parking. The baseline uses 1 m voxels and the bonus run uses 0.5 m.

## Setup

I used Ubuntu 24.04, ROS 2 Jazzy Desktop, RViz and [RKO-LIO v0.4.2](https://github.com/PRBonn/rko_lio/tree/4b46678ecc0fcbd7d651faa833c064e8d27c9c4e). Both configurations use the Leg-KILO calibration from that release. Run the commands from the repository root in terminals with ROS 2 loaded.

    sudo apt install ros-jazzy-rko-lio python3-venv
    python3 -m venv .venv
    .venv/bin/pip install rosbags==0.11.0 evo==1.32.0

Download park.bag and parking_tum.txt from [Leg-KILO](https://github.com/ouguangjun/legkilo-dataset#rosbag-download) into data/ and convert the two sensor topics once.

    sha256sum -c results/inputs.sha256
    .venv/bin/rosbags-convert --src data/park.bag --dst data/parking --include-topic /points_raw /imu_raw

## Replay

Run each command in a separate terminal. Wait for RKO-LIO to report that the node is up before starting playback.

    python3 scripts/capture.py poses.tum

    python3 scripts/odometry.py baseline

    python3 scripts/playback.py data/parking

After playback, wait four seconds for the last poses, then stop the other two terminals with Ctrl+C.

    .venv/bin/python scripts/evaluate.py . data/parking_tum.txt --tolerance 0.05 --rpe-delta 1 --rpe-unit s --est-frame velodyne --ref-frame velodyne

Move poses.tum, metrics.csv and trajectory.pdf to a new directory before repeating with bonus instead of baseline. Capture requires a new output file.

## Results

Run | ATE RMSE (m) | 1 s RPE RMSE (m) | Segment RPE
--- | ---: | ---: | ---:
[Baseline](results/parking-baseline) | 0.179 | 0.101 | 3.09%
[Bonus](results/parking-bonus) | 0.187 | 0.083 | 2.62%
