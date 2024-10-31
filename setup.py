from setuptools import setup, find_namespace_packages

setup(
    name="data_science",
    version="1.0.0",
    description="A package for the data science portion of the project",
    author="Bradley et al.",
    author_email="",
    url="",
    packages=find_namespace_packages(include=["data_science.*"]),
    namespace_packages=["data_science"],
    include_package_data=True
)