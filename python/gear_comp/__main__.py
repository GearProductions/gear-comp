"""`python -m gear_comp`: the connection check (gear_comp.selftest); `python -m gear_comp help` prints the
package's overview."""

import sys

import gear_comp
from gear_comp import selftest

if len(sys.argv) > 1 and sys.argv[1] in ("help", "--help", "-h"):
    print(gear_comp.__doc__)
    sys.exit(0)
sys.exit(selftest.run())
