import os
from glob import glob
from setuptools import find_packages, setup

package_name = "robodost_medicine"

data_files = [
    ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
]

model_files = [f for f in glob("models/*") if os.path.isfile(f) and f.endswith((".pt", ".engine"))]
if model_files:
    data_files.append(("share/" + package_name + "/models", model_files))

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Abdullah Feyyaz Ekici",
    maintainer_email="ekici.abdullahfeyyaz@gmail.com",
    description="Accessible Medicine Enrollment, Turkish Yellow Pharmacy Label Parser, and Clock-Based Voice Reminder ROS2 Package",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "medicine_node = robodost_medicine.medicine_node:main",
            "reminder_daemon = robodost_medicine.reminder_daemon_node:main",
        ],
    },
)
