#!/usr/bin/env python3
"""ROS2 node: /cmd_vel -> C26 mecanum wheel serial commands.

Converts Twist velocity to $Car:fl,fr,rl,rr! format.
Signed wheel speeds in m/s; explicit geometry and arming required.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c26_isaac.control_link import open_link, wheel_speeds
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_srvs.srv import Trigger


class CmdVelCarBridge(Node):
    def __init__(self):
        super().__init__('cmd_vel_car_bridge')
        for name, value in (('port',''),('baud',115200),('wheel_base',0.0),
                            ('track_width',0.0),('max_speed',0.0)):
            self.declare_parameter(name,value)
        geometry = {k:self.get_parameter(k).value for k in ('wheel_base','track_width','max_speed')}
        wheel_speeds(0,0,0,**geometry)  # reject missing configuration before opening a port
        self.link = open_link(self.get_parameter('port').value,
                              baud=self.get_parameter('baud').value, **geometry)
        self.sub = self.create_subscription(Twist,'/cmd_vel',self._cb,10)
        self.create_service(Trigger,'~/arm',self._arm)
        self.create_service(Trigger,'~/stop',self._stop)

    def _arm(self, request, response):
        response.success = self.link.request_arm()
        response.message = 'Handshake requested; motion awaits firmware acknowledgement'
        return response

    def _stop(self, request, response):
        response.success = self.link.stop()
        response.message = 'Host locked; physical stopping requires field verification'
        return response

    def _cb(self, msg):
        self.link.submit_twist(msg.linear.x,msg.linear.y,msg.angular.z)

    def destroy_node(self):
        self.link.close()
        self.link.wire.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelCarBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
