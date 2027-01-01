"""`python -m adam`: the connection check (adam.selftest); `python -m adam help` prints the
package's overview."""

import sys

import adam
from adam import selftest

if len(sys.argv) > 1 and sys.argv[1] in ("help", "--help", "-h"):
    print(adam.__doc__)
    sys.exit(0)
sys.exit(selftest.run())
