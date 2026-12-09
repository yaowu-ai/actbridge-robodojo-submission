"""The device knowledge the code agent is given, with the numbers taken from the device card."""

from __future__ import annotations

from pathlib import Path

from actbridge.device.card import DeviceCard

TEMPLATE = Path(__file__).with_name("knowledge.md")


def device_knowledge(card: DeviceCard) -> str:
    head = card.cameras["cam_head"]
    return TEMPLATE.read_text().format(
        left_x=card.arms["left"].base[0], right_x=card.arms["right"].base[0], mount_y=card.arms["left"].base[1],
        table_z=round(card.table.z, 3), width=head.width, height=head.height, fingertip=card.gripper.fingertip_offset,
        miss=card.gripper.miss_threshold, hop=card.manipulation.hop_length, turn=card.manipulation.max_turn_deg,
        clearance=card.contact.table_clearance, tolerance=card.reach.tolerance, zoom=card.perception.show_zoom_max,
    )
