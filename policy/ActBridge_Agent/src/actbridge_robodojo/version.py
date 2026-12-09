"""The policy's version, written into every trace record.

1.0 was the first public release of ActBridge_Agent. Internally it is version 4.3.2: 4.3.1 (the code of almost all of
our seed-0 self-test run v4.3.1-s0) plus a time limit on cells that compute without moving the robot, packaged as
an XPolicyLab adapter. 1.1 is 1.0 without the episode's step limit: the agent neither reads it nor is told the
steps used or left. 1.2 is 1.1 without the skills, constants and advice that had been developed from rollouts on
RoboDojo's layouts (committee review of 2026-12-08; docs/development_log.md).
"""

VERSION = "1.2"
INTERNAL_VERSION = "4.3.2"
