from glob import glob

from setuptools import setup

package_name = "navigation_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Darren",
    maintainer_email="todo@example.com",
    description="Stand-in world for testing the navigation stack end to end.",
    license="LicenseRef-NotSpecified",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "sim_world = navigation_sim.sim_node:main",
            "make_test_map = navigation_sim.map_world:main",
            "integration_probe = navigation_sim.integration_probe:main",
        ],
    },
)
