"""Dual-mode persistence layer: Google Cloud Storage + Firestore, with local disk fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas import AuditReport, BrandProfile, ContactInquiry, Project

logger = logging.getLogger("brandguard.storage")


class StorageRepository:
    """Persists BrandProfiles, AuditReports, and binary asset/proof files."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.local_root = Path(settings.local_data_dir)
        self._use_gcp = False
        self._firestore = None
        self._gcs_client = None

        if settings.storage_backend in ("auto", "gcp"):
            try:
                from google.cloud import firestore, storage

                self._firestore = firestore.Client(project=settings.gcp_project_id)
                self._gcs_client = storage.Client(project=settings.gcp_project_id)
                # Lightweight bucket handle check (no network call until blob ops)
                self._bucket = self._gcs_client.bucket(settings.gcs_bucket_name)
                if settings.storage_backend == "gcp":
                    self._use_gcp = True
                else:
                    # Verify bucket & firestore are reachable in auto mode
                    if self._bucket.exists(timeout=3.0):
                        self._use_gcp = True
                        logger.info("Using GCP Firestore + GCS bucket %s", settings.gcs_bucket_name)
            except Exception as exc:
                if settings.storage_backend == "gcp":
                    raise
                logger.info("GCP storage unavailable (%s); using local store %s", exc, self.local_root)

        if not self._use_gcp:
            (self.local_root / "brands").mkdir(parents=True, exist_ok=True)
            (self.local_root / "projects").mkdir(parents=True, exist_ok=True)
            (self.local_root / "audits").mkdir(parents=True, exist_ok=True)
            (self.local_root / "files").mkdir(parents=True, exist_ok=True)
            (self.local_root / "contacts").mkdir(parents=True, exist_ok=True)
            (self.local_root / "webhook_events").mkdir(parents=True, exist_ok=True)
            (self.local_root / "audit_cache").mkdir(parents=True, exist_ok=True)

    @property
    def backend_name(self) -> str:
        return "gcp" if self._use_gcp else "local"

    # --- Binary blobs (GCS or local) ---

    def save_blob(self, object_path: str, data: bytes, content_type: str) -> str:
        clean_path = object_path.lstrip("/")
        if self._use_gcp and self._bucket is not None:
            blob = self._bucket.blob(clean_path)
            blob.upload_from_string(data, content_type=content_type)
            return f"gs://{self.settings.gcs_bucket_name}/{clean_path}"
        dest = self.local_root / "files" / clean_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return f"local://{clean_path}"

    def read_blob(self, object_path: str) -> bytes | None:
        clean_path = object_path.lstrip("/")
        if self._use_gcp and self._bucket is not None:
            blob = self._bucket.blob(clean_path)
            if not blob.exists():
                return None
            return blob.download_as_bytes()
        src = self.local_root / "files" / clean_path
        if not src.exists():
            return None
        return src.read_bytes()

    # --- Brand Profiles ---

    def save_brand(self, profile: BrandProfile) -> BrandProfile:
        payload = profile.model_dump()
        if self._use_gcp and self._firestore is not None:
            self._firestore.collection("brand_profiles").document(profile.brand_id).set(payload)
        else:
            path = self.local_root / "brands" / f"{profile.brand_id}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return profile

    def get_brand(self, brand_id: str) -> BrandProfile | None:
        if self._use_gcp and self._firestore is not None:
            doc = self._firestore.collection("brand_profiles").document(brand_id).get()
            if not doc.exists:
                return None
            return BrandProfile.model_validate(doc.to_dict())
        path = self.local_root / "brands" / f"{brand_id}.json"
        if not path.exists():
            return None
        return BrandProfile.model_validate_json(path.read_text(encoding="utf-8"))

    def list_brands(self) -> list[BrandProfile]:
        if self._use_gcp and self._firestore is not None:
            docs = self._firestore.collection("brand_profiles").order_by("created_at").stream()
            return [BrandProfile.model_validate(d.to_dict()) for d in docs]
        items: list[BrandProfile] = []
        for path in sorted((self.local_root / "brands").glob("*.json")):
            items.append(BrandProfile.model_validate_json(path.read_text(encoding="utf-8")))
        items.sort(key=lambda b: b.created_at)
        return items

    def delete_brand(self, brand_id: str) -> bool:
        if self._use_gcp and self._firestore is not None:
            ref = self._firestore.collection("brand_profiles").document(brand_id)
            if not ref.get().exists:
                return False
            ref.delete()
            return True
        path = self.local_root / "brands" / f"{brand_id}.json"
        if not path.exists():
            return False
        path.unlink()
        return True

    # --- Audits ---

    def save_audit(self, report: AuditReport) -> AuditReport:
        payload: dict[str, Any] = report.model_dump()
        if self._use_gcp and self._firestore is not None:
            self._firestore.collection("audits").document(report.audit_id).set(payload)
        else:
            path = self.local_root / "audits" / f"{report.audit_id}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return report

    def get_audit(self, audit_id: str) -> AuditReport | None:
        if self._use_gcp and self._firestore is not None:
            doc = self._firestore.collection("audits").document(audit_id).get()
            if not doc.exists:
                return None
            return AuditReport.model_validate(doc.to_dict())
        path = self.local_root / "audits" / f"{audit_id}.json"
        if not path.exists():
            return None
        return AuditReport.model_validate_json(path.read_text(encoding="utf-8"))

    def list_audits(self, limit: int = 20) -> list[AuditReport]:
        if self._use_gcp and self._firestore is not None:
            from google.cloud import firestore

            docs = (
                self._firestore.collection("audits")
                .order_by("created_at", direction=firestore.Query.DESCENDING)
                .limit(limit)
                .stream()
            )
            return [AuditReport.model_validate(d.to_dict()) for d in docs]
        items: list[AuditReport] = []
        for path in (self.local_root / "audits").glob("*.json"):
            items.append(AuditReport.model_validate_json(path.read_text(encoding="utf-8")))
        items.sort(key=lambda a: a.created_at, reverse=True)
        return items[:limit]

    # --- Contact Inquiries & Webhook Idempotency ---

    def save_contact_inquiry(self, inquiry: ContactInquiry) -> ContactInquiry:
        payload = inquiry.model_dump()
        if self._use_gcp and self._firestore is not None:
            self._firestore.collection("contact_inquiries").document(inquiry.inquiry_id).set(payload)
        else:
            path = self.local_root / "contacts" / f"{inquiry.inquiry_id}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return inquiry

    def mark_webhook_event_once(self, event_id: str) -> bool:
        """Returns True if this webhook event_id has NOT been seen yet; False on duplicate retry."""
        safe_id = "".join(c for c in event_id if c.isalnum() or c in "-_")[:96]
        if not safe_id:
            return True
        if self._use_gcp and self._firestore is not None:
            ref = self._firestore.collection("webhook_events").document(safe_id)
            try:
                ref.create({"event_id": safe_id})
                return True
            except Exception:
                return False
        path = self.local_root / "webhook_events" / f"{safe_id}.flag"
        if path.exists():
            return False
        path.write_text("seen", encoding="utf-8")
        return True

    def get_cached_audit(self, cache_key: str) -> AuditReport | None:
        safe = "".join(c for c in cache_key if c.isalnum() or c in "-_")[:128]
        if self._use_gcp and self._firestore is not None:
            doc = self._firestore.collection("audit_cache").document(safe).get()
            if doc.exists:
                return AuditReport.model_validate(doc.to_dict())
            return None
        path = self.local_root / "audit_cache" / f"{safe}.json"
        if path.exists():
            return AuditReport.model_validate_json(path.read_text(encoding="utf-8"))
        return None

    def save_cached_audit(self, cache_key: str, report: AuditReport) -> None:
        safe = "".join(c for c in cache_key if c.isalnum() or c in "-_")[:128]
        payload = report.model_dump()
        if self._use_gcp and self._firestore is not None:
            self._firestore.collection("audit_cache").document(safe).set(payload)
            return
        path = self.local_root / "audit_cache" / f"{safe}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # --- Projects ---

    def save_project(self, project: Project) -> Project:
        payload = project.model_dump()
        if self._use_gcp and self._firestore is not None:
            self._firestore.collection("projects").document(project.project_id).set(payload)
        else:
            path = self.local_root / "projects" / f"{project.project_id}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return project

    def get_project(self, project_id: str) -> Project | None:
        if self._use_gcp and self._firestore is not None:
            doc = self._firestore.collection("projects").document(project_id).get()
            if not doc.exists:
                return None
            return Project.model_validate(doc.to_dict())
        path = self.local_root / "projects" / f"{project_id}.json"
        if not path.exists():
            return None
        return Project.model_validate_json(path.read_text(encoding="utf-8"))

    def list_projects(self) -> list[Project]:
        if self._use_gcp and self._firestore is not None:
            docs = self._firestore.collection("projects").order_by("created_at").stream()
            return [Project.model_validate(d.to_dict()) for d in docs]
        items: list[Project] = []
        for path in sorted((self.local_root / "projects").glob("*.json")):
            items.append(Project.model_validate_json(path.read_text(encoding="utf-8")))
        items.sort(key=lambda p: p.updated_at, reverse=True)
        return items
