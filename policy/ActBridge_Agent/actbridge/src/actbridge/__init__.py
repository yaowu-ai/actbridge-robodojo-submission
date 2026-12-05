"""actbridge: learn how a device behaves and expose it as checked, model-callable primitives."""

import argparse

from actbridge.device.card import DeviceCard


def main() -> None:
    parser = argparse.ArgumentParser(description="actbridge device tools")
    sub = parser.add_subparsers(dest="command", required=True)
    describe = sub.add_parser("describe", help="print a built-in device card")
    describe.add_argument("device", help="built-in card name, e.g. robodojo_dual_x5")
    args = parser.parse_args()
    if args.command == "describe":
        print(DeviceCard.builtin(args.device).model_dump_json(indent=2))
