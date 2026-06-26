from setuptools import setup, find_packages

with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='tdanet',
    version='1.0.0',
    author='TDANet Authors',
    author_email='contact@tdanet.org',
    description='TDANet: Topological Data Analysis Neural Network for Hyperspectral Image Classification',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/TDANet',
    packages=find_packages(exclude=['tests*', 'scripts*', 'notebooks*', 'docs*']),
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Image Recognition',
    ],
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.24.0',
        'scipy>=1.10.0',
        'scikit-learn>=1.3.0',
        'gudhi>=3.9.0',
        'ripser>=0.6.4',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'tqdm>=4.65.0',
        'PyYAML>=6.0.1',
    ],
    entry_points={
        'console_scripts': [
            'tdanet-train=scripts.train_tdanet:main',
            'tdanet-eval=scripts.evaluate_tdanet:main',
        ],
    },
)
