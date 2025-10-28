# Visual SLAM-based Body Measurement System

This project implements a body measurement system using Visual SLAM technology on monocular video input. It extracts 3D point clouds from video frames and estimates various body measurements like chest, waist, biceps, and more.

## Features

- Extract frames from a video input
- Run Visual SLAM to generate 3D point cloud of the person
- Segment the person from the background point cloud
- Calculate body part circumferences and surface area
- Export measurement results to JSON for easy integration
- Optional 3D visualization of segmented point cloud

## Requirements

- Python 3.8+
- OpenCV
- NumPy
- Open3D
- SciPy
- PyYAML

## Installation
pip install opencv-python numpy open3d scipy pyyaml

## clone vslam repository
repo: https://github.com/Gongsta/vSLAM-py

## add files to root directory
- eval
- config.yaml
- optimizer.py
- slam.py
- utils.py
- vo.py


## Usage
Run the main script with your video file:
python body_measure_vslam.py your_video_file.mp4
The program outputs measurements on the console and saves results in a JSON file named `body_measurements.json`.

## Configuration
Camera intrinsics and SLAM parameters are loaded from `config.yaml`. Adjust these according to your camera setup.
