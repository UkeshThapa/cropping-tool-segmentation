from setuptools import setup, find_packages
import codecs
import os

here = os.path.abspath(os.path.dirname(__file__))

with codecs.open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
    long_description = "\n" + fh.read()

VERSION = '0.0.1'
DESCRIPTION = 'This package can segment the lungs from the xray and crop the lung part and also provide the coordinate in csv file'
LONG_DESCRIPTION = 'This package can segment the lungs from the xray and crop the lung part and also provide the coordinate in csv file'

# Setting up
setup(
    name="cropping_tool",
    version=VERSION,
    author="Ukesh Thapa",
    author_email="<yukeshthapa8@gmail.com>",
    description=DESCRIPTION,
    long_description_content_type="text/markdown",
    long_description=long_description,
    project_urls={
    'Source': 'https://github.com/UkeshThapa/cropping-tool',
    'Tracker': 'https://github.com/UkeshThapa/cropping-tool/issues',
      },
    packages=find_packages(),
    install_requires=['numpy','tqdm','opencv-python','Pillow', 'scipy'],
    keywords=['python', 'neural', 'machine learning', 'deep learning','artificial intelligence'],
    classifiers=[
        "Development Status :: 1 - Planning",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Operating System :: Unix",
        "Operating System :: Microsoft :: Windows",
    ],
    python_requires='<=5',

)