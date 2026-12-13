from glob import glob

from setuptools import setup

name = 'panda_vision_servo'

setup(
    name=name,
    version='0.1.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', glob('launch/*.launch.py')),
        ('share/' + name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Vision-guided pick-and-place for a simulated Franka Panda.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sim_node = panda_vision_servo.sim_node:main',
            'vision_node = panda_vision_servo.vision_node:main',
            'servo_node = panda_vision_servo.servo_node:main',
        ],
    },
)
