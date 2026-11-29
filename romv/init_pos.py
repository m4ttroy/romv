#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TwistStamped


class InitialPositionController(Node):
    def __init__(self):
        super().__init__('initial_position_controller')

        # Target position in the local frame
        self.target_x =  5.0
        self.target_y =  0.0
        self.target_z = -2.0

        # Velocity approach parameters
        self.kp_xy = 0.9
        self.kp_z = 0.7
        self.max_speed_xy = 1.0
        self.max_speed_z = 1.0

        # Switch to position setpoints inside this 3D distance
        self.switch_distance = 1.0  # metres

        # Pose feedback
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        self.pose_received = False

        # Modes: "velocity" -> "position"
        self.mode = 'velocity'

        self.pose_subscriber    = self.create_subscription(PoseStamped,'/rov_0/pose',self.pose_callback, qos_profile_sensor_data)
        self.velocity_publisher = self.create_publisher(TwistStamped,'/rov_0/mavros/setpoint_velocity/cmd_vel', qos_profile_sensor_data)
        self.position_publisher = self.create_publisher(PoseStamped,'/rov_0/mavros/setpoint_position/local', qos_profile_sensor_data)
        self.timer = self.create_timer(0.1, self.control_loop)

        self.get_logger().info(
            f'Controller started. Target=({self.target_x}, {self.target_y}, {self.target_z}) m'
        )

    def pose_callback(self, msg: PoseStamped):
        self.current_x = msg.pose.position.x
        self.current_y = msg.pose.position.y
        self.current_z = msg.pose.position.z
        self.pose_received = True

    @staticmethod
    def clamp(value, limit):
        return max(-limit, min(limit, value))

    def control_loop(self):
        if not self.pose_received:
            self.get_logger().warning('Waiting for pose feedback...', throttle_duration_sec=2.0)
            return

        ex = self.target_x - self.current_x
        ey = self.target_y - self.current_y
        ez = self.target_z - self.current_z
        distance = math.sqrt(ex**2 + ey**2 + ez**2)

        now = self.get_clock().now().to_msg()

        if distance > self.switch_distance:
            vx = self.kp_xy * ex
            vy = self.kp_xy * ey
            speed_xy = math.hypot(vx, vy)
            if speed_xy > self.max_speed_xy:
                scale = self.max_speed_xy / speed_xy
                vx *= scale
                vy *= scale

            msg = TwistStamped()
            msg.header.stamp = now
            msg.header.frame_id = 'map'
            msg.twist.linear.x = vx
            msg.twist.linear.y = vy
            msg.twist.linear.z = self.clamp(self.kp_z * ez, self.max_speed_z)
            self.velocity_publisher.publish(msg)
            mode = 'velocity'
        else:
            msg = PoseStamped()
            msg.header.stamp = now
            msg.header.frame_id = 'map'
            msg.pose.position.x = self.target_x
            msg.pose.position.y = self.target_y
            msg.pose.position.z = self.target_z
            msg.pose.orientation.w = 1.0
            self.position_publisher.publish(msg)
            mode = 'position'

        self.get_logger().info(
            f'Mode={mode} | Pos=({self.current_x:.2f}, {self.current_y:.2f}, {self.current_z:.2f}) | '
            f'Dist={distance:.2f}m',
            throttle_duration_sec=1.0
        )


def main(args=None):
    rclpy.init(args=args)
    node = InitialPositionController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()