from glob import glob

from setuptools import setup

package_name = "first_responder_navigation"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/behavior_trees", glob("behavior_trees/*.xml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Darren",
    maintainer_email="todo@example.com",
    description="Nav2 navigation stack and Cost Service for the search and rescue RC car.",
    license="LicenseRef-NotSpecified",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "cost_service = first_responder_navigation.cost_service_node:main",
            "keepout_mask = first_responder_navigation.keepout_mask_node:main",
            "localisation_watchdog = first_responder_navigation.localisation_watchdog_node:main",
            "make_arena_zones = first_responder_navigation.make_arena_zones:main",
            "mock_mission = first_responder_navigation.mock_mission:main",
            "check_robot = first_responder_navigation.check_robot:main",
            "bench_planning = first_responder_navigation.bench_planning:main",
            "odom_localisation = first_responder_navigation.odom_localisation_node:main",
            "path_follower = first_responder_navigation.path_follower_node:main",
        ],
    },
)
