class ActBridgeError(RuntimeError):
    """Base class for actionable actbridge failures."""


class DeviceError(ActBridgeError):
    """The device or its observation does not match what the card promises."""


class PerceptionError(ActBridgeError):
    """A perception estimate could not be produced from the observation."""


class GatewayError(ActBridgeError):
    """The LLM gateway failed or returned an unusable response."""


class GatewayRejected(GatewayError):
    """The gateway refused this request outright (HTTP 4xx other than 429); retrying it unchanged won't help.

    Carries the request payload so the caller can save it, and change what it sends.
    """

    def __init__(self, message: str, status: int, payload: dict):
        super().__init__(message)
        self.status = status
        self.payload = payload
