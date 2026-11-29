#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import numpy as np


class ROVFormationController(Node):
    def __init__(self):
        super().__init__('rov_formation_controller')

        # Desired relative offsets for followers in leader's frame [dx, dy, dz]
        self.offsets = {
            'rov_1': np.array([-4.0, -4.0, 0.0]),
            'rov_2': np.array([-4.0,  4.0, 0.0]),
        }

        # Gains, anti-windup, deadband, and safety limits
        self.kp = 0.8
        self.ki = 0.02
        self.max_integral = 1.0
        self.max_vel = 0.4
        self.deadband = 0.15
        self.min_leader_dist = 2.0
        self.dt = 0.05

        self.integral_error = {
            'rov_1': np.zeros(3),
            'rov_2': np.zeros(3),
        }
        self.states = {'rov_0': None, 'rov_1': None, 'rov_2': None}

        for name in self.states:
            self.create_subscription(
                Odometry,
                f'/{name}/odometry',
                lambda msg, n=name: self.odom_callback(n, msg),
                qos_profile_sensor_data,
            )

        self.publishers_map = {
            'rov_1': self.create_publisher(Twist, '/rov_1/mavros/setpoint_velocity/cmd_vel', 10),
            'rov_2': self.create_publisher(Twist, '/rov_2/mavros/setpoint_velocity/cmd_vel', 10),
        }

        self.timer = self.create_timer(self.dt, self.control_loop)
        self.get_logger().info('ROV formation controller started (followers: rov_1, rov_2).')

    def odom_callback(self, name: str, msg: Odometry):
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        self.states[name] = {
            'pos': np.array([pos.x, pos.y, pos.z]),
            'yaw': yaw,
        }

    def publish_zero(self, pub):
        pub.publish(Twist())

    def control_loop(self):
        if self.states['rov_0'] is None:
            self.get_logger().warning('Waiting for leader (rov_0) odometry...', throttle_duration_sec=2.0)
            return

        leader_pos = self.states['rov_0']['pos']
        leader_yaw = self.states['rov_0']['yaw']

        self.get_logger().info(
            f'rov_0 Pos=({leader_pos[0]:.2f}, {leader_pos[1]:.2f}, {leader_pos[2]:.2f}) | '
            f'Yaw={np.degrees(leader_yaw):.1f} deg',
            throttle_duration_sec=1.0,
        )

        # Rotation matrix from leader frame to global frame (yaw around Z)
        R = np.array([
            [np.cos(leader_yaw), -np.sin(leader_yaw), 0.0],
            [np.sin(leader_yaw),  np.cos(leader_yaw), 0.0],
            [0.0,                 0.0,                1.0],
        ])

        for follower_name, pub in self.publishers_map.items():
            if self.states[follower_name] is None:
                self.get_logger().warning(
                    f'Waiting for {follower_name} odometry...',
                    throttle_duration_sec=2.0,
                )
                continue

            follower_pos = self.states[follower_name]['pos']
            desired_pos = leader_pos + R @ self.offsets[follower_name]
            error = desired_pos - follower_pos
            dist = float(np.linalg.norm(error))

            # Stop pushing inside deadband and bleed integral to prevent stationary drift/lunge
            if dist < self.deadband:
                self.integral_error[follower_name] *= 0.8
                self.publish_zero(pub)
                continue

            # Reset integral components where error sign opposes accumulated integral
            sign_flip = (error * self.integral_error[follower_name]) < 0.0
            self.integral_error[follower_name][sign_flip] = 0.0

            self.integral_error[follower_name] = np.clip(
                self.integral_error[follower_name] + error * self.dt,
                -self.max_integral,
                self.max_integral,
            )

            control_cmd = self.kp * error + self.ki * self.integral_error[follower_name]

            # Prevent moving closer than min_leader_dist to the leader
            to_leader = leader_pos - follower_pos
            leader_dist = float(np.linalg.norm(to_leader))
            if leader_dist < self.min_leader_dist and leader_dist > 1e-6:
                leader_dir = to_leader / leader_dist
                into_leader = float(np.dot(control_cmd, leader_dir))
                if into_leader > 0.0:
                    control_cmd = control_cmd - into_leader * leader_dir

            twist = Twist()
            twist.linear.x = float(np.clip(control_cmd[0], -self.max_vel, self.max_vel))
            twist.linear.y = float(np.clip(control_cmd[1], -self.max_vel, self.max_vel))
            twist.linear.z = float(np.clip(control_cmd[2], -self.max_vel, self.max_vel))
            pub.publish(twist)

            self.get_logger().info(
                f'{follower_name} Pos=({follower_pos[0]:.2f}, {follower_pos[1]:.2f}, {follower_pos[2]:.2f}) | '
                f'Desired=({desired_pos[0]:.2f}, {desired_pos[1]:.2f}, {desired_pos[2]:.2f}) | '
                f'Err={dist:.2f}m',
                throttle_duration_sec=1.0,
            )


def main(args=None):
    rclpy.init(args=args)
    node = ROVFormationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()