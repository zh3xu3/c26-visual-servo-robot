"""
Vision-to-Goal: convert pixel coordinates from OpenMV camera
to robot-relative goal coordinates for navigation.
"""

import numpy as np


class VisionToGoal:
    def __init__(self, camera_fov=60.0, image_width=320, image_height=240):
        self.camera_fov = camera_fov
        self.image_width = image_width
        self.image_height = image_height

    def pixel_to_angle(self, pixel_x, pixel_y) -> float:
        """Pixel coordinates -> horizontal angle (degrees).
        Image center = 0 deg, left negative, right positive.
        """
        angle = (pixel_x - self.image_width / 2) / self.image_width * self.camera_fov
        return angle

    def estimate_distance_from_size(self, bbox_width, bbox_height, known_size) -> float:
        """Estimate distance based on object size in image (pinhole model).

        Args:
            bbox_width: bounding box width in pixels
            bbox_height: bounding box height in pixels
            known_size: real-world size of the object in meters

        Returns:
            Estimated distance in meters
        """
        focal_length = self.image_width / (2 * np.tan(np.radians(self.camera_fov / 2)))
        # Use the larger dimension for more stable estimate
        pixel_size = max(bbox_width, bbox_height)
        if pixel_size < 1:
            return float("inf")
        distance = known_size * focal_length / pixel_size
        return distance

    def detect_in_lidar(self, lidar_scan, target_angle, fov=10.0) -> float:
        """Find distance to target in LiDAR scan around target_angle.

        Args:
            lidar_scan: numpy array (60,), distances in meters (0-10)
            target_angle: target direction in degrees (0-360)
            fov: search window in degrees (default 10)

        Returns:
            Minimum distance in the search window (meters)
        """
        num_rays = len(lidar_scan)
        angle_step = 360.0 / num_rays
        ray_angles = np.arange(num_rays) * angle_step

        # Wrap angle difference to [-180, 180]
        diff = ray_angles - target_angle
        diff = (diff + 180) % 360 - 180

        mask = np.abs(diff) <= fov / 2
        if not mask.any():
            return float("inf")

        return float(np.min(lidar_scan[mask]))

    def compute_goal(
        self, pixel_x, pixel_y, lidar_scan=None, camera_height=0.3
    ) -> tuple:
        """Convert pixel coordinates to robot-relative goal (x, y).

        Args:
            pixel_x: target pixel x in image
            pixel_y: target pixel y in image
            lidar_scan: optional numpy array (60,) of distances
            camera_height: camera mounting height in meters (default 0.3)

        Returns:
            (goal_x, goal_y) relative to robot in meters
        """
        angle_deg = self.pixel_to_angle(pixel_x, pixel_y)
        angle_rad = np.radians(angle_deg)

        if lidar_scan is not None:
            distance = self.detect_in_lidar(lidar_scan, angle_deg)
            if distance == float("inf"):
                distance = self._estimate_from_camera(pixel_y, camera_height)
        else:
            distance = self._estimate_from_camera(pixel_y, camera_height)

        goal_x = distance * np.cos(angle_rad)
        goal_y = distance * np.sin(angle_rad)
        return goal_x, goal_y

    def _estimate_from_camera(self, pixel_y, camera_height) -> float:
        """Fallback: estimate distance from camera height and pixel y.

        Assumes camera looks slightly downward. Objects lower in the image
        (larger pixel_y) are closer. Uses a simple linear model:
          - image bottom (pixel_y=240) -> ~0.3m (directly below)
          - image top (pixel_y=0) -> ~5.0m (far away)
        """
        # Linear interpolation: bottom=close, top=far
        ratio = (self.image_height - pixel_y) / self.image_height
        min_dist = camera_height  # directly below camera
        max_dist = 5.0  # far field
        distance = min_dist + ratio * (max_dist - min_dist)
        return distance


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    v2g = VisionToGoal()

    print("=== VisionToGoal Tests ===\n")

    # Test 1: pixel_to_angle
    print("1. pixel_to_angle")
    for px in [0, 80, 160, 240, 320]:
        a = v2g.pixel_to_angle(px, 120)
        print(f"   px={px:3d} -> angle={a:+.1f} deg")

    # Test 2: estimate_distance_from_size
    print("\n2. estimate_distance_from_size (known_size=0.05m)")
    for bw in [100, 50, 20, 10]:
        d = v2g.estimate_distance_from_size(bw, bw, 0.05)
        print(f"   bbox={bw}px -> dist={d:.2f}m")

    # Test 3: detect_in_lidar
    print("\n3. detect_in_lidar")
    fake_lidar = np.ones(60) * 5.0
    fake_lidar[10] = 1.5  # obstacle at 60 deg
    fake_lidar[11] = 1.5
    dist = v2g.detect_in_lidar(fake_lidar, target_angle=60, fov=10)
    print(f"   target=60 deg -> dist={dist:.2f}m (expected ~1.5)")
    dist = v2g.detect_in_lidar(fake_lidar, target_angle=180, fov=10)
    print(f"   target=180 deg -> dist={dist:.2f}m (expected ~5.0)")

    # Test 4: compute_goal (with LiDAR)
    print("\n4. compute_goal (with LiDAR)")
    gx, gy = v2g.compute_goal(160, 120, lidar_scan=fake_lidar)
    print(f"   center pixel (160,120) -> goal=({gx:.2f}, {gy:.2f})")
    gx, gy = v2g.compute_goal(200, 120, lidar_scan=fake_lidar)
    print(f"   right pixel (200,120)  -> goal=({gx:.2f}, {gy:.2f})")

    # Test 5: compute_goal (without LiDAR)
    print("\n5. compute_goal (no LiDAR, camera_height=0.3m)")
    gx, gy = v2g.compute_goal(160, 200)
    print(f"   near pixel (160,200)   -> goal=({gx:.2f}, {gy:.2f})")
    gx, gy = v2g.compute_goal(160, 50)
    print(f"   far pixel (160,50)     -> goal=({gx:.2f}, {gy:.2f})")

    print("\nDone.")
