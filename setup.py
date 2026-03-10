"""
Crypto-RL-Trading-Portfolio Setup
==================================

Installation:
    pip install -e .

"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="crypto-rl-trading",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Deep Reinforcement Learning for Bitcoin Trading with Curriculum Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/Crypto-RL-Trading-Portfolio",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/Crypto-RL-Trading-Portfolio/issues",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Financial and Insurance Industry",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial :: Investment",
    ],
    package_dir={"": "."},
    packages=find_packages(where="."),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.2.0",
        "sb3-contrib>=2.2.0",
        "torch>=2.0.0",
        "tensorflow>=2.15.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scikit-learn>=1.3.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "yfinance>=0.2.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.1.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipywidgets>=8.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "train-curriculum=train_curriculum:main",
            "evaluate-model=evaluate:main",
            "backtest=backtest:main",
            "quickstart=quickstart:main",
        ],
    },
)
