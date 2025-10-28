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
# vSLAM-py Configuration File
# Camera intrinsics (calibrate for your device; units in pixels)
camera_intrinsics:
  fx: 800.0  # Focal length x
  fy: 800.0  # Focal length y
  cx: 640.0  # Principal point x (half of image width for 1280x720)
  cy: 360.0  # Principal point y (half of image height)
  k1: 0.0    # Radial distortion coefficient 1
  k2: 0.0    # Radial distortion coefficient 2
  p1: 0.0    # Tangential distortion coefficient 1
  p2: 0.0    # Tangential distortion coefficient 2

# SLAM processing settings
slam_settings:
  num_features: 1000  # Number of ORB features to detect per frame
  scale_factor: 1.2   # Pyramid scale factor for feature detection
  num_levels: 8       # Number of pyramid levels
  ini_th_fast: 20     # Initial FAST threshold
  min_th_fast: 7      # Minimum FAST threshold
  matcher_threshold: 50  # Hamming distance threshold for feature matching
  enable_loop_closure: true  # Enable loop closure for better mapping
  loop_closure_threshold: 0.1  # Similarity threshold for loop detection

# Processing options
processing:
  frame_rate: 1.0     # Frames per second to process (for video input)
  depth_estimation: true  # Enable depth estimation from stereo/motion
  point_cloud_resolution: 0.01  # Voxel size for downsampling point cloud (in meters)
  output_pointcloud: true  # Generate and save point cloud after processing
  debug_visualization: false  # Enable OpenCV visualization during SLAM (set to true for debugging)

# Advanced settings (optional, for fine-tuning)
advanced:
  max_frames: 1000    # Maximum frames to process (to avoid memory issues)
  bundle_adjustment: true  # Enable bundle adjustment for optimization
  keyframe_threshold: 0.5  # Minimum distance for new keyframe (in meters)

Camera intrinsics and SLAM parameters are loaded from `config.yaml`. Adjust these according to your camera setup.