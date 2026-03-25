import threading
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import WrenchStamped

MAX_POINTS = 2000
TIME_WINDOW = 10.0  # seconds of data to show


class FTVisualizerNode(Node):
    def __init__(self):
        super().__init__('ft_visualizer')
        self._lock = threading.Lock()
        self._times: deque = deque(maxlen=MAX_POINTS)
        self._fx: deque = deque(maxlen=MAX_POINTS)
        self._fy: deque = deque(maxlen=MAX_POINTS)
        self._fz: deque = deque(maxlen=MAX_POINTS)
        self._tx: deque = deque(maxlen=MAX_POINTS)
        self._ty: deque = deque(maxlen=MAX_POINTS)
        self._tz: deque = deque(maxlen=MAX_POINTS)
        self._t0 = None

        self.create_subscription(
            WrenchStamped,
            '/ft_sensor_data',
            self._wrench_callback,
            10,
        )
        self.get_logger().info("Subscribed to /ft_sensor_data")

    def _wrench_callback(self, msg: WrenchStamped):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self._lock:
            if self._t0 is None:
                self._t0 = t
            self._times.append(t - self._t0)
            self._fx.append(msg.wrench.force.x)
            self._fy.append(msg.wrench.force.y)
            self._fz.append(msg.wrench.force.z)
            self._tx.append(msg.wrench.torque.x)
            self._ty.append(msg.wrench.torque.y)
            self._tz.append(msg.wrench.torque.z)

    def get_data(self):
        with self._lock:
            return (
                list(self._times),
                list(self._fx), list(self._fy), list(self._fz),
                list(self._tx), list(self._ty), list(self._tz),
            )


def main(args=None):
    rclpy.init(args=args)
    node = FTVisualizerNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, (ax_force, ax_torque) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('FT Sensor Data — /ft_sensor_data')

    ax_force.set_title('Force')
    ax_force.set_xlabel('Time (s)')
    ax_force.set_ylabel('Force (N)')
    line_fx, = ax_force.plot([], [], label='Fx', color='tab:red')
    line_fy, = ax_force.plot([], [], label='Fy', color='tab:green')
    line_fz, = ax_force.plot([], [], label='Fz', color='tab:blue')
    ax_force.legend(loc='upper left')
    ax_force.grid(True)

    ax_torque.set_title('Torque')
    ax_torque.set_xlabel('Time (s)')
    ax_torque.set_ylabel('Torque (Nm)')
    line_tx, = ax_torque.plot([], [], label='Tx', color='tab:red')
    line_ty, = ax_torque.plot([], [], label='Ty', color='tab:green')
    line_tz, = ax_torque.plot([], [], label='Tz', color='tab:blue')
    ax_torque.legend(loc='upper left')
    ax_torque.grid(True)

    def update(_frame):
        times, fx, fy, fz, tx, ty, tz = node.get_data()
        if not times:
            return line_fx, line_fy, line_fz, line_tx, line_ty, line_tz

        line_fx.set_data(times, fx)
        line_fy.set_data(times, fy)
        line_fz.set_data(times, fz)
        line_tx.set_data(times, tx)
        line_ty.set_data(times, ty)
        line_tz.set_data(times, tz)

        for ax in (ax_force, ax_torque):
            ax.relim()
            ax.autoscale_view()
            t_max = times[-1]
            ax.set_xlim(max(0.0, t_max - TIME_WINDOW), t_max + 0.5)

        return line_fx, line_fy, line_fz, line_tx, line_ty, line_tz

    _ani = animation.FuncAnimation(fig, update, interval=100, blit=False)
    plt.tight_layout()
    plt.show()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
