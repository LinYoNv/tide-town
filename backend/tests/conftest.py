"""Shared pytest configuration for Private RP Town backend tests.

Default ``RP_TOWN_WALK_SECONDS_PER_HOP`` to ``"0"`` at test-suite load time so
existing integration tests that boot ``create_app()`` and immediately assert
``character_states.room_id`` continue to pass unmodified without affecting the
production default (``DEFAULT_WALK_SECONDS_PER_HOP = 5.0`` in ``app.config``).

Individual transit tests can still override the value cleanly via
``monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", ...)`` or
``monkeypatch.delenv("RP_TOWN_WALK_SECONDS_PER_HOP", raising=False)``.
"""

from __future__ import annotations

import os

os.environ.setdefault("RP_TOWN_WALK_SECONDS_PER_HOP", "0")
