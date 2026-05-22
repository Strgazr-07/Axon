"""
axon — Agent Runtime Architecture

A small model running inside axon consistently outperforms a raw top-tier model
on accuracy at roughly 1/14th the cost. Not by training a better model — by building
a better process around existing small models.
"""

__version__ = "0.5.0"

from axon.mesh import axon
from axon.workspace import AxonSession

__all__ = ["axon", "AxonSession", "__version__"]
