from glob import glob

from setuptools import setup

package_name = 'yolo_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Koko',
    maintainer_email='todo@example.com',
    description='YOLO perception: standee positions and the exit clue.',
    license='LicenseRef-NotSpecified',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'perception_node = yolo_perception.perception_node:main',
            'report_node = yolo_perception.report_node:main',
        ],
    },
)
