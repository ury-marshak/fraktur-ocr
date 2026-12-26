"""Incremental replay from existing M3.5 inputs, before deskew and trim."""
from . import freeze, stress, details

if __name__ == '__main__':
    for module in (freeze, stress, details):
        module.run(early_only=True)
