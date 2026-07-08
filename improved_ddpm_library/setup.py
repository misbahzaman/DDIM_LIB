from setuptools import setup, find_packages
import os

# Read dependencies from requirements.txt
# This is not always recommended for setup.py, better to list them directly
# or use more sophisticated dependency management, but simple for now.
try:
    with open('requirements.txt') as f:
        required = f.read().splitlines()
except FileNotFoundError:
    print("Warning: requirements.txt not found. Listing common dependencies.")
    required = [
        'torch>=1.9.0',
        'torchvision>=0.10.0',
        'numpy>=1.20.0',
        'matplotlib>=3.3.0',
        'tqdm>=4.60.0',
        'Pillow>=8.0.0',
    ]


# Get long description from README.md
long_description = "A Denoising Diffusion Probabilistic Model (DDPM) library in PyTorch."
if os.path.exists("README.md"):
    with open("README.md", "r", encoding="utf-8") as fh:
        long_description = fh.read()

setup(
    name='ddpm_pytorch_lib', # Choose a unique name for PyPI if you publish
    version='0.1.1', # Increment version as you make changes
    author='Misbah',
    author_email='misbu117@gmail.com',
    description='A Denoising Diffusion Probabilistic Model (DDPM) library in PyTorch.',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/misbahzaman/DDPM_LIB.git', # Optional: Your GitHub repo URL
    license='MIT', # Or your preferred license
    packages=find_packages(exclude=['examples*', 'tests*']), # Finds your 'ddpm' package
    install_requires=required,
    classifiers=[
        'Development Status :: 3 - Alpha', # Or '4 - Beta', '5 - Production/Stable'
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    python_requires='>=3.7',
)