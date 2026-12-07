"""Shared vision code used by both the edge agent and the cloud workers.

Everything here is pure image and model code with no I/O beyond reading model
files, so the edge and the workers run identical detection and recognition
logic.
"""
