from setuptools import setup, find_packages

package_name = "cpm_lab_dpc_core"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test", "*.egg-info", ".venv"]),
    zip_safe=True,
)