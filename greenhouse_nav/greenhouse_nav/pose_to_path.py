import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Path


class PoseToPath(Node):
    """Accumulate /poseimu poses into a nav_msgs/Path for RViz trajectory display."""

    def __init__(self):
        super().__init__('pose_to_path')
        self._path = Path()
        self._path.header.frame_id = 'odom'
        self.create_subscription(
            PoseWithCovarianceStamped, '/poseimu', self._cb, 10)
        self._pub = self.create_publisher(Path, '/replay/path', 10)

    def _cb(self, msg: PoseWithCovarianceStamped):
        ps = PoseStamped()
        ps.header = msg.header
        ps.pose = msg.pose.pose
        self._path.poses.append(ps)
        self._path.header.stamp = msg.header.stamp
        self._pub.publish(self._path)


def main(args=None):
    rclpy.init(args=args)
    node = PoseToPath()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
