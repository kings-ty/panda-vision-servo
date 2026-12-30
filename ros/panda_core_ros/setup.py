from setuptools import setup

setup(
    name="panda_core_ros",
    version="0.1.0",
    packages=["panda_core_ros"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/panda_core_ros"]),
                ("share/panda_core_ros", ["package.xml"]),
                ("share/panda_core_ros/launch", ["launch/sort.launch.py"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["sim_node = panda_core_ros.sim_node:main",
                                      "sorter_node = panda_core_ros.sorter_node:main"]},
)
