from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database

if TYPE_CHECKING:
    from app.world.transit_service import CharacterTransitService


@dataclass
class AppContainer:
    """Shared dependency container attached to FastAPI app.state.container."""

    settings: Settings
    db: Database
    secrets: SecretManager
    auth_service: Any = None
    wire_inspector: Any = None
    llm_client: Any = None
    decision_client: Any = None
    prompt_composer: Any = None
    timeline_service: Any = None
    window_bridge_summary_service: Any = None
    turn_orchestrator: Any = None
    # M2 services
    ws_hub: Any = None
    map_service: Any = None
    state_service: Any = None
    calendar_context: Any = None
    rest_gate: Any = None
    schedule_service: Any = None
    background_life: Any = None
    transit_service: CharacterTransitService | None = None
    # M3 services
    air_coordinator: Any = None
    worldbook_engine: Any = None
    memory_retriever: Any = None
    memory_summarizer: Any = None
    backstage_service: Any = None
    directed_scene_service: Any = None
    # M4 reserved services
    tts_service: Any = None
    proactive_engine: Any = None
    push_dispatcher: Any = None
    # Wardrobe & daily outfit service
    wardrobe_service: Any = None
    # Image generation engine service
    image_gen_service: Any = None
    # Optional TV watch-together service
    tv_service: Any = None
    # Optional QQ mobile bridge (OneBot v11) service
    qq_bridge_service: Any = None
