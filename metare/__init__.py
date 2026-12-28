"""MetaRE: metamorphic testing of quantum resource estimators."""
import os

# The QDK sends usage telemetry by default; MetaRE never lets it.
os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")

__version__ = "0.1.0"
