"""Make plugin imports available to pytest, including pytest 6 and editors."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "python-lib"))
