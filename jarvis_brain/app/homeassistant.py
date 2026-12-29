"""The one thing the brain asks Home Assistant itself: is guest mode on?"""

import logging
from typing import Any

API_URL = "http://supervisor/core/api"

_LOGGER = logging.getLogger("jarvis")


class GuestMode:
    def __init__(self, http: Any, token: str, entity_id: str) -> None:
        self._http = http
        self._url = f"{API_URL}/states/{entity_id}"
        self._headers = {"Authorization": f"Bearer {token}"}
        # Until Home Assistant has answered once, assume guests: better to learn nothing.
        self._last = True

    async def is_on(self) -> bool:
        try:
            response = await self._http.get(self._url, headers=self._headers, timeout=1.5)
            if response.status_code == 404:
                self._last = False
            elif response.status_code == 200:
                # An unavailable switch counts as on, for the same reason.
                self._last = response.json().get("state") != "off"
            else:
                _LOGGER.warning("Guest mode unknown: HTTP %s", response.status_code)
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("Guest mode unknown: %s", type(err).__name__)
        return self._last
