"""Test script to verify module imports work correctly."""

import sys
sys.path.insert(0, '.')

try:
    from coalhada.config import parameters
    print("config/parameters.py: OK")
except Exception as e:
    print(f"config/parameters.py: FAILED - {e}")

try:
    from coalhada.models import sigmoid
    print("models/sigmoid.py: OK")
except Exception as e:
    print(f"models/sigmoid.py: FAILED - {e}")

try:
    from coalhada.models import kinetic
    print("models/kinetic.py: OK")
except Exception as e:
    print(f"models/kinetic.py: FAILED - {e}")

try:
    from coalhada.models import derivatives
    print("models/derivatives.py: OK")
except Exception as e:
    print(f"models/derivatives.py: FAILED - {e}")

try:
    from coalhada.data import synthetic
    print("data/synthetic.py: OK")
except Exception as e:
    print(f"data/synthetic.py: FAILED - {e}")

try:
    from coalhada.analysis import cutting_point
    print("analysis/cutting_point.py: OK")
except Exception as e:
    print(f"analysis/cutting_point.py: FAILED - {e}")

try:
    from coalhada.visualization import plots
    print("visualization/plots.py: OK")
except Exception as e:
    print(f"visualization/plots.py: FAILED - {e}")

print("\nAll imports test completed.")