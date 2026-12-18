"""Application configuration and Secret Manager integration."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("brandguard.config")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and Secret Manager."""

    model_config = SettingsConfigDict(env_prefix="BRANDGUARD_", extra="ignore")

    app_name: str = "Quno"
    gcp_project_id: str = os.getenv("GOOGLE_CLOUD_PROJECT", "geminisprint26del-4656")
    gcp_region: str = os.getenv("GCP_REGION", "asia-south1")
    gemini_location: str = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
    gemini_audit_model: str = "gemini-3.5-flash-lite"
    gemini_ingest_model: str = "gemini-4-hydrogen"
    gemini_image_edit_model: str = "gemini-3.1-flash-lite-image"

    gcs_bucket_name: str = "geminisprint26del-4656-brandguard-assets"
    storage_backend: str = "auto"  # "auto" | "gcp" | "local"
    local_data_dir: str = ".local_data"

    use_secret_manager: bool = True
    workspace_access_key: str = "dev-local-key"
    slack_signing_secret: str = "UNCONFIGURED"
    slack_bot_token: str = "UNCONFIGURED"
    teams_webhook_secret: str = "UNCONFIGURED"
    whatsapp_secret: str = "UNCONFIGURED"
    whatsapp_access_token: str = "UNCONFIGURED"
    whatsapp_verify_token: str = "brandguard-verify"

    ai_mode: str = "auto"  # "auto" | "vertex" | "mock"
    max_image_bytes: int = 20 * 1024 * 1024
    max_video_bytes: int = 50 * 1024 * 1024
    max_video_seconds: float = 65.0
    max_video_keyframes: int = 12


def _fetch_secret(project_id: str, secret_id: str) -> str | None:
    """Fetches the latest version of a GCP Secret Manager secret, if accessible."""
    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{project_id}/secrets/{secret_id}/versions/latest"
        response = client.access_secret_version(request={"name": name}, timeout=5.0)
        value = response.payload.data.decode("utf-8").strip()
        return value if value else None
    except Exception as exc:  # pragma: no cover - depends on GCP runtime
        logger.debug("Secret %s unavailable via Secret Manager: %s", secret_id, exc)
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns cached Settings, hydrating secrets from GCP Secret Manager when running in cloud."""
    settings = Settings()
    in_cloud_run = bool(os.getenv("K_SERVICE"))
    if settings.use_secret_manager and (in_cloud_run or os.getenv("BRANDGUARD_LOAD_SECRETS") == "1"):
        secret_map = {
            "workspace_access_key": "brandguard-workspace-key",
            "slack_signing_secret": "brandguard-slack-signing-secret",
            "slack_bot_token": "brandguard-slack-bot-token",
            "teams_webhook_secret": "brandguard-teams-webhook-secret",
            "whatsapp_secret": "brandguard-whatsapp-secret",
        }
        for attr, secret_id in secret_map.items():
            val = _fetch_secret(settings.gcp_project_id, secret_id)
            if val and val != "UNCONFIGURED":
                setattr(settings, attr, val)
    return settings
