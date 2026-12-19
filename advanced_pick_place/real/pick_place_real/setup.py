from glob import glob
import os

from setuptools import find_packages, setup

package_name = "pick_place_real"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy", "PyYAML"],
    zip_safe=True,
    maintainer="team14",
    maintainer_email="team14@example.com",
    description="Advanced pick-and-place: camera cube pose + SAC policy runner",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "cube_pose_node = pick_place_real.cube_pose_node:main",
            "policy_runner = pick_place_real.policy_runner:main",
            "save_snapshot = pick_place_real.save_snapshot:main",
        ],
    },
)
