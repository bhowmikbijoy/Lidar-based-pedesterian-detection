import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/bijoy/ros2_ws/install/lidar_pedestrian_detector'
