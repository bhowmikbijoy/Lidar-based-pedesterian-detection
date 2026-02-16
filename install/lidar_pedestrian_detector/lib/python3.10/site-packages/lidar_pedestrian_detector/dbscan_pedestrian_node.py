#!/usr/bin/env python3
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from sklearn.cluster import DBSCAN


class DbscanPedestrianDetector(Node):
    def __init__(self):
        super().__init__('dbscan_pedestrian_detector')

        # ---------------- Parameters ----------------
        self.declare_parameter('input_topic', '/lidar_points')

        # DBSCAN params
        self.declare_parameter('eps', 0.8)
        self.declare_parameter('min_samples', 5)

        # Pedestrian-like bounding box limits [m]
        self.declare_parameter('min_width', 0.2)
        self.declare_parameter('max_width', 1.2)
        self.declare_parameter('min_depth', 0.2)
        self.declare_parameter('max_depth', 1.5)
        self.declare_parameter('min_height', 0.5)
        self.declare_parameter('max_height', 2.5)

        # Intensity threshold (if intensity exists in the cloud)
        self.declare_parameter('min_intensity', 0.0)

        # Region of interest (front of sensor)
        self.declare_parameter('min_x', 0.0)
        self.declare_parameter('max_x', 40.0)
        self.declare_parameter('min_y', -15.0)
        self.declare_parameter('max_y', 15.0)

        # Height filter to remove ground/ceiling
        self.declare_parameter('min_z', -1.0)
        self.declare_parameter('max_z', 3.0)

        input_topic = self.get_parameter('input_topic').get_parameter_value().string_value

        self.sub_cloud = self.create_subscription(
            PointCloud2,
            input_topic,
            self.cloud_callback,
            10
        )

        self.pub_markers = self.create_publisher(MarkerArray, '/dbscan_pedestrians', 10)

        self.get_logger().info(f"DBSCAN pedestrian detector subscribed to {input_topic}")

    def cloud_to_xyz_filtered(self, cloud_msg: PointCloud2) -> np.ndarray:
        """Convert PointCloud2 to Nx3 numpy array with ROI, height and intensity filtering."""

        has_intensity = any(f.name == 'intensity' for f in cloud_msg.fields)
        min_intensity = float(self.get_parameter('min_intensity').value)

        min_x = float(self.get_parameter('min_x').value)
        max_x = float(self.get_parameter('max_x').value)
        min_y = float(self.get_parameter('min_y').value)
        max_y = float(self.get_parameter('max_y').value)
        min_z = float(self.get_parameter('min_z').value)
        max_z = float(self.get_parameter('max_z').value)

        points = []

        if has_intensity:
            for x, y, z, intensity in point_cloud2.read_points(
                cloud_msg, field_names=('x', 'y', 'z', 'intensity'), skip_nans=True
            ):
                if intensity < min_intensity:
                    continue
                if not (min_x <= x <= max_x and min_y <= y <= max_y and min_z <= z <= max_z):
                    continue
                points.append([x, y, z])
        else:
            for x, y, z in point_cloud2.read_points(
                cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True
            ):
                if not (min_x <= x <= max_x and min_y <= y <= max_y and min_z <= z <= max_z):
                    continue
                points.append([x, y, z])

        if not points:
            return np.empty((0, 3), dtype=np.float32)

        return np.asarray(points, dtype=np.float32)

    def cloud_callback(self, msg: PointCloud2):
        pts = self.cloud_to_xyz_filtered(msg)
        if pts.size == 0:
            return

        xy = pts[:, :2]

        eps = float(self.get_parameter('eps').value)
        min_samples = int(self.get_parameter('min_samples').value)

        if pts.shape[0] < min_samples:
            return

        db = DBSCAN(eps=eps, min_samples=min_samples).fit(xy)
        labels = db.labels_

        unique_labels = set(labels)
        unique_labels.discard(-1)  # remove noise

        marker_array = MarkerArray()

        # Delete previous markers
        delete_all = Marker()
        delete_all.action = Marker.DELETEALL
        delete_all.header.frame_id = msg.header.frame_id
        delete_all.header.stamp = msg.header.stamp
        marker_array.markers.append(delete_all)

        min_w = float(self.get_parameter('min_width').value)
        max_w = float(self.get_parameter('max_width').value)
        min_d = float(self.get_parameter('min_depth').value)
        max_d = float(self.get_parameter('max_depth').value)
        min_h = float(self.get_parameter('min_height').value)
        max_h = float(self.get_parameter('max_height').value)

        marker_id = 0

        for k in unique_labels:
            cluster_pts = pts[labels == k]
            if cluster_pts.shape[0] < min_samples:
                continue

            x_min, y_min, z_min = np.min(cluster_pts, axis=0)
            x_max, y_max, z_max = np.max(cluster_pts, axis=0)

            width = abs(x_max - x_min)
            depth = abs(y_max - y_min)
            height = abs(z_max - z_min)

            if not (min_w <= width <= max_w and min_d <= depth <= max_d and min_h <= height <= max_h):
                continue

            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            cz = (z_min + z_max) / 2.0

            marker = Marker()
            marker.header.frame_id = msg.header.frame_id
            marker.header.stamp = msg.header.stamp
            marker.ns = "dbscan_pedestrians"
            marker.id = marker_id
            marker_id += 1

            marker.type = Marker.CUBE
            marker.action = Marker.ADD

            marker.pose.position.x = float(cx)
            marker.pose.position.y = float(cy)
            marker.pose.position.z = float(cz)
            marker.pose.orientation.w = 1.0

            marker.scale.x = float(width)
            marker.scale.y = float(depth)
            marker.scale.z = float(height)

            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.6

            marker.lifetime.sec = 0
            marker.lifetime.nanosec = int(0.1 * 1e9)

            marker_array.markers.append(marker)

        self.pub_markers.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = DbscanPedestrianDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
