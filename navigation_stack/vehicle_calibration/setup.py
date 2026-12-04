from glob import glob

from setuptools import setup

package_name = "vehicle_calibration"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Darren",
    maintainer_email="todo@example.com",
    description="Measure the car's acceleration, braking and turning radius for the math models.",
    license="LicenseRef-NotSpecified",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "calibrate = vehicle_calibration.runner_node:main",
            "analyse_run = vehicle_calibration.analyse_cli:main",
        ],
    },
)
