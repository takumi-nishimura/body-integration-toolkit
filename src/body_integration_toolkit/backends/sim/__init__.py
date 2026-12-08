"""Simulated body backends. Importing this package requires the ``sim`` extra."""

from .mujoco import MujocoBackend

__all__ = ["MujocoBackend"]
