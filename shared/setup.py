from setuptools import setup, find_packages

setup(
    name="neural-agent-shared",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "pydantic-settings>=2.7",
        "google-generativeai>=0.8",
        "chromadb>=0.6",
        "motor>=3.6",
        "pymongo>=4.9,<4.10",
    ],
)
