"""The policy's version, written into every trace record.

1.0 was the first public release of ActBridge_Agent. Internally it is version 4.3.2: 4.3.1 (the code of almost all of
our seed-0 self-test run v4.3.1-s0) plus a time limit on cells that compute without moving the robot, packaged as
an XPolicyLab adapter. 1.1 is 1.0 without the episode's step limit: the agent neither reads it nor is told the
steps used or left (committee review of 2026-12-08; docs/development_log.md).
"""

VERSION = "1.1"
INTERNAL_VERSION = "4.3.2"
