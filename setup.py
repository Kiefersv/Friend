""" set up file """
from setuptools import setup, find_packages

requirements = [
    "numpy",
    "pyphot",
    "xarray",
    "matplotlib",
    "netcdf4",
    "h5netcdf",
]

setup(
    name='friend',
    version='1.0.0',
    packages=find_packages(),
    install_requires=requirements,
    include_package_data=True,
    url='',
    author='Sven Kiefer',
    author_email='kiefersv.mail@gmail.com',
    description='Brown Dwarf Mass Estimator',
)

