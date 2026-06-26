"""
Sphinx documentation configuration for TDANet.
"""
import os
import sys
sys.path.insert(0, os.path.abspath('../..'))

project = 'TDANet'
copyright = '2025, TDANet Authors'
author = 'TDANet Authors'
release = '1.0.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'myst_parser',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

autodoc_member_order = 'bysource'
napoleon_google_docstring = True
napoleon_numpy_docstring = False
