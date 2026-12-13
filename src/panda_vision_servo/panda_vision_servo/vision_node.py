"""camera/image_raw -> target/error (and an annotated target/debug_image)."""
from array import array

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .detection import detect_red


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        self.min_area = self.declare_parameter('min_area', 30.0).value
        # x, y: pixel error from the ROI centre. z: box width in px, 0 = not visible.
        self.error_pub = self.create_publisher(PointStamped, 'target/error', 10)
        self.debug_pub = self.create_publisher(
            Image, 'target/debug_image', qos_profile_sensor_data)
        self.create_subscription(
            Image, 'camera/image_raw', self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        if msg.encoding != 'rgb8':
            self.get_logger().error(
                f'Expected rgb8, got {msg.encoding}', throttle_duration_sec=5.0)
            return
        rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        rgb = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        target = detect_red(rgb, self.min_area)

        out = PointStamped(header=msg.header)
        if target:
            out.point.x, out.point.y, out.point.z = target.err_x, target.err_y, target.width
        self.error_pub.publish(out)

        if self.debug_pub.get_subscription_count():
            canvas = rgb.copy()
            if target:
                x, y, w, h = target.box
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
            self.debug_pub.publish(Image(
                header=msg.header, height=msg.height, width=msg.width,
                encoding='rgb8', step=msg.width * 3, data=array('B', canvas.tobytes())))


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
