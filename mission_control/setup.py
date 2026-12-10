from setuptools import setup

setup(
    name='mission_control',
    version='0.1.0',
    packages=['mission_control'],
    package_data={'mission_control': ['web/*.html']},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/mission_control']),
        ('share/mission_control', ['package.xml']),
        ('share/mission_control/config', ['config/rc_test_zones.yaml']),
        (
            'share/mission_control/launch',
            ['launch/mock_demo.launch.py', 'launch/dashboard.launch.py', 'launch/rc_test.launch.py'],
        ),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mission_controller = mission_control.controller:main',
            'mission_dashboard = mission_control.dashboard:main',
            'mock_world = mission_control.mock_world:main',
            'mock_viewpoint = mission_control.mock_viewpoint:main',
            'rc_navigation = mission_control.rc_navigation:main',
        ],
    },
)
