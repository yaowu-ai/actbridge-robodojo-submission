"""The policy's version, written into every trace record.

1.0 is the first public release of ActBridge_Agent. Internally it is version 4.3.2: 4.3.1 (the code of almost all of
our seed-0 self-test run v4.3.1-s0) plus a time limit on cells that compute without moving the robot, packaged as
an XPolicyLab adapter (docs/development_log.md).
"""

VERSION = "1.0"
INTERNAL_VERSION = "4.3.2"
