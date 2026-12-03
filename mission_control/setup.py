from setuptools import setup

setup(
    name='mission_control',
    version='0.1.0',
    packages=['mission_control'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/mission_control']),
        ('share/mission_control', ['package.xml']),
        ('share/mission_control/launch', ['launch/mock_demo.launch.py']),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mission_controller = mission_control.controller:main',
            'mock_world = mission_control.mock_world:main',
        ],
    },
)
