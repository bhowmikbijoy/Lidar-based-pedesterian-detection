from setuptools import setup
from setuptools import find_packages

package_name = 'lidar_pedestrian_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bijoy',
    maintainer_email='you@example.com',
    description='DBSCAN pedestrian detector for LiDAR',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'dbscan_pedestrian_node = lidar_pedestrian_detector.dbscan_pedestrian_node:main',
        ],
    },
)
