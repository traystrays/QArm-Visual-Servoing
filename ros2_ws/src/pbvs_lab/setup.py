from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'pbvs_lab'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='evanlicanada@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'img_pr = pbvs_lab.PBVS_image_processing:main',
            'state_mac = pbvs_lab.PBVS_state_machine:main',
            'camera_watchdog = pbvs_lab.camera_watchdog:main',
            'web_view = pbvs_lab.web_view:main',
        ],
    },
)
