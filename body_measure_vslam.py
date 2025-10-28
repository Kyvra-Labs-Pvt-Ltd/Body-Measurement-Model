import cv2
import numpy as np
import open3d as o3d
import os
import sys
import yaml
import json
from datetime import datetime
from slam import Tracking

# Load config
class Config:
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)

try:
    with open('config.yaml', 'r') as f:
        config_dict = yaml.safe_load(f)
    config = Config(config_dict)
except FileNotFoundError:
    print("config.yaml not found. Using default camera parameters.")
    # Default config
    config = Config({
        'camera_intrinsics': {
            'fx': 800.0,
            'fy': 800.0,
            'cx': 320.0,
            'cy': 240.0
        }
    })

# Constants for measurements
BODY_HEIGHT_RATIO = 1.7 
WAIST_HEIGHT_RATIO = 0.4 
CHEST_HEIGHT_RATIO = 0.55
STOMACH_HEIGHT_RATIO = 0.45
SEAT_HEIGHT_RATIO = 0.2
BICEP_HEIGHT_RATIO = 0.65
FOREARM_HEIGHT_RATIO = 0.55
THIGH_HEIGHT_RATIO = 0.3
CALF_HEIGHT_RATIO = 0.1

def extract_frames(video_path, output_dir='frames', fps=2):
    """Extract frames from video at given FPS."""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return []
        
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    step = max(1, frame_rate // fps)
    count = 0
    
    frame_paths = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % step == 0:
            frame_path = f'{output_dir}/frame_{count:06d}.jpg'
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)
        count += 1
    cap.release()
    return frame_paths

def create_depth_from_rgb(rgb_image):
    """Create a simple depth map from RGB image."""
    height, width = rgb_image.shape[:2]
    # Simple depth based on intensity (brighter = closer)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
    depth = (255 - gray.astype(np.float32)) / 255.0 * 2.0 + 0.5  # 0.5-2.5 meters
    return depth

def run_vslam_and_get_pointcloud(frame_paths):
    """Run vSLAM on frames to get 3D point cloud."""
    if len(frame_paths) == 0:
        return np.array([])
        
    # Initialize tracking with camera intrinsics from config
    tracker = Tracking(
        cx=config.camera_intrinsics.cx,
        cy=config.camera_intrinsics.cy,
        fx=config.camera_intrinsics.fx,
        baseline=1,
        initial_pose=np.eye(4),
        visualize=False,  # Disable visualization for processing
        save_path=False   # Disable saving poses to file
    )
    
    print(f"Processing {len(frame_paths)} frames with SLAM...")
    
    # Process each frame
    for i, img_path in enumerate(frame_paths):
        try:
            rgb_img = cv2.imread(img_path)
            if rgb_img is None:
                continue
                
            # Create depth from RGB
            depth_img = create_depth_from_rgb(rgb_img)
            timestamp = float(i)
            
            # Track this frame
            tracker.track(rgb_img, depth_img, timestamp)
            
            if i % 10 == 0:
                print(f"Processed {i+1}/{len(frame_paths)} frames")
                
        except Exception as e:
            print(f"Error processing frame {i}: {e}")
            continue
    
    # Extract 3D points from all map points
    points_3d = []
    if hasattr(tracker, 'map_points') and tracker.map_points:
        for map_point in tracker.map_points:
            if map_point is not None and hasattr(map_point, 'position'):
                points_3d.append(map_point.position)
    
    print(f"Extracted {len(points_3d)} 3D points from SLAM")
    return np.array(points_3d) if points_3d else np.array([])

def segment_person_pointcloud(points):
    """segmentation"""
    if len(points) == 0:
        return np.array([])
        
    try:
        # Basic filter: Remove outliers and focus on central object
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # Remove statistical outliers
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # Downsample for speed
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        
        points = np.asarray(pcd.points)
        if len(points) == 0:
            return np.array([])
        
        # Filter by height (assume person is standing)
        y_values = points[:, 1]
        height_threshold = np.percentile(y_values, 20)  # Bottom 20%
        mask = points[:, 1] > height_threshold
        
        return points[mask]
        
    except Exception as e:
        print(f"Error in segmentation: {e}")
        return points

def measure_body_parts(points):
    """Measure body parts using height-based slicing and circumference."""
    if len(points) == 0:
        return {}
    
    try:
        # Sort points by height
        points = points[np.argsort(points[:, 1])]
        
        # Find height range
        min_y, max_y = np.min(points[:, 1]), np.max(points[:, 1])
        height_range = max_y - min_y
        
        if height_range == 0:
            return {}
        
        # Scale to realistic height (assuming person is ~1.7m tall)
        scale_factor = BODY_HEIGHT_RATIO / height_range
        scaled_points = points * scale_factor
        
        # Helper: Circumference at a height ratio
        def get_circumference_at_ratio(ratio):
            target_height = min_y * scale_factor + ratio * height_range * scale_factor
            slice_thickness = 0.05 * scale_factor  # 5cm slice
            slice_mask = np.abs(scaled_points[:, 1] - target_height) < slice_thickness
            slice_points = scaled_points[slice_mask]
            
            if len(slice_points) < 3:
                return 0
            xz_points = slice_points[:, [0, 2]]
            try:
                hull = cv2.convexHull(xz_points.astype(np.float32))
                perimeter = cv2.arcLength(hull, True)
                return perimeter * 100  # Convert to cm
            except:
                return 0
        
        # Calculate measurements
        measurements = {
            'chest': get_circumference_at_ratio(CHEST_HEIGHT_RATIO),
            'stomach': get_circumference_at_ratio(STOMACH_HEIGHT_RATIO),
            'waist': get_circumference_at_ratio(WAIST_HEIGHT_RATIO),
            'seat': get_circumference_at_ratio(SEAT_HEIGHT_RATIO),
            'left_bicep': get_circumference_at_ratio(BICEP_HEIGHT_RATIO) * 0.4,
            'right_bicep': get_circumference_at_ratio(BICEP_HEIGHT_RATIO) * 0.4,
            'left_forearm': get_circumference_at_ratio(FOREARM_HEIGHT_RATIO) * 0.3,
            'right_forearm': get_circumference_at_ratio(FOREARM_HEIGHT_RATIO) * 0.3,
            'left_thigh': get_circumference_at_ratio(THIGH_HEIGHT_RATIO) * 0.45,
            'right_thigh': get_circumference_at_ratio(THIGH_HEIGHT_RATIO) * 0.45,
            'left_calf': get_circumference_at_ratio(CALF_HEIGHT_RATIO) * 0.35,
            'right_calf': get_circumference_at_ratio(CALF_HEIGHT_RATIO) * 0.35,
        }
        
        # Calculate surface area
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(scaled_points)
            pcd.estimate_normals()
            mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
            measurements['surface_area'] = mesh.get_surface_area() * 10000  # cm²
        except:
            measurements['surface_area'] = 0
        
        return measurements
        
    except Exception as e:
        print(f"Error in measurement: {e}")
        return {}
    
def save_to_json(measurements, video_path, output_file='body_measurements.json'):
    """Save measurements to JSON file."""
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'video_source': os.path.basename(video_path),
        'measurements': {k: round(v, 2) for k, v in measurements.items()}
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=4)
    
    print(f"Saved to: {output_file}")
    return output_file

def main(video_path):
    print("=== Body Measurements ===")
    print(f"Processing video: {video_path}")
    
    # Step 1: Extract frames
    print("\nExtracting frames from video...")
    frame_paths = extract_frames(video_path)
    print(f"Extracted {len(frame_paths)} frames")
    
    if len(frame_paths) == 0:
        print("No frames extracted")
        return
    
    # Step 2: Run vSLAM and get point cloud
    print("\nRunning Visual SLAM to generate 3D point cloud...")
    points = run_vslam_and_get_pointcloud(frame_paths)
    print(f"Generated point cloud with {len(points)} points")
    
    if len(points) == 0:
        print("No 3D points generated. SLAM may have failed.")
        print("This could be due to:")
        print("- Insufficient visual features in the video")
        print("- Too much motion blur")
        print("- Poor lighting conditions")
        return
    
    # Step 3: Segment person
    print("\nSegmenting person from point cloud...")
    person_points = segment_person_pointcloud(points)
    print(f"Segmented {len(person_points)} points for person")
    
    if len(person_points) == 0:
        print("No person points found after segmentation.")
        return
    
    # Step 4: Measure body parts
    print("\n Measuring body parts...")
    measurements = measure_body_parts(person_points)
    
    if not measurements:
        print("Failed to compute measurements.")
        return
    
    # Display results
    print("\nResults:")
    print("=" * 50)
    
    for part, value in measurements.items():
        if 'area' in part.lower():
            print(f"{part.replace('_', ' ').title():15s}: {value:8.2f} cm²")
        else:
            print(f"{part.replace('_', ' ').title():15s}: {value:8.2f} cm")
            
            
    #save result in json 
    save_to_json(measurements, video_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python body_measure_vslam.py <video_path>")
        print("Example: python body_measure_vslam.py sample_video.mp4")
        sys.exit(1)
    
    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f" Error: Video file '{video_path}' not found.")
        sys.exit(1)
        
    main(video_path)
