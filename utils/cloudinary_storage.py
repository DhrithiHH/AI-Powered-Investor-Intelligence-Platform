import os
import time
import urllib.request
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_PDF_CACHE_TTL_SECONDS = 60.0
_pdf_list_cache: dict[str, object] = {"expires_at": 0.0, "files": []}


def invalidate_pdf_cache() -> None:
    """Clear the cached Cloudinary PDF listing."""
    _pdf_list_cache["expires_at"] = 0.0
    _pdf_list_cache["files"] = []


def get_cloudinary_config():
    """Configure and verify Cloudinary settings."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    api_key = os.getenv("CLOUDINARY_API_KEY")
    api_secret = os.getenv("CLOUDINARY_API_SECRET")

    if not (cloud_name and api_key and api_secret):
        return None

    import cloudinary
    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret,
        secure=True,
    )
    return cloudinary


def upload_pdf(file_path: str, filename: str) -> str | None:
    """
    Upload a local PDF file to Cloudinary under 'investor_reports' folder.
    Returns the permanent secure HTTPS URL, or None if Cloudinary is not configured.
    """
    cfg = get_cloudinary_config()
    if not cfg:
        return None

    import cloudinary.uploader

    # Clean filename for public_id (remove .pdf extension as Cloudinary appends format)
    stem_name = Path(filename).stem

    response = cloudinary.uploader.upload(
        file_path,
        resource_type="auto",
        folder="investor_reports",
        public_id=stem_name,
        overwrite=True,
        access_mode="public",
    )

    invalidate_pdf_cache()
    return response.get("secure_url")


def list_pdfs(use_cache: bool = True) -> list[dict]:
    """
    List PDF files stored in Cloudinary under the 'investor_reports/' folder.
    Checks both 'image' (auto-detected PDFs) and 'raw' (legacy uploads).
    Uses a short in-memory TTL cache to avoid repeated Admin API calls per page load.
    """
    now = time.monotonic()
    if use_cache and now < float(_pdf_list_cache["expires_at"]):
        return list(_pdf_list_cache["files"])

    cfg = get_cloudinary_config()
    if not cfg:
        return []

    import cloudinary.api

    files_by_name: dict[str, dict] = {}

    def _collect(resources: list[dict], default_rt: str = "image") -> None:
        for res in resources:
            public_id = res.get("public_id", "")
            base_name = Path(public_id).name
            fmt = res.get("format")
            if fmt and not base_name.lower().endswith(f".{fmt.lower()}"):
                display_name = f"{base_name}.{fmt}"
            else:
                display_name = base_name

            if not display_name.lower().endswith(".pdf"):
                continue

            secure_url = res.get("secure_url")
            if not secure_url:
                continue

            files_by_name[display_name] = {
                "name": display_name,
                "size_bytes": res.get("bytes", 0),
                "cloud_url": secure_url,
                "view_url": secure_url,
                "download_url": secure_url,
                "resource_type": res.get("resource_type", default_rt),
                "source": "cloudinary",
            }

    # Query 'raw' first, then 'image' so viewable 'image' PDFs take precedence on name collisions.
    for resource_type in ("raw", "image"):
        try:
            result = cloudinary.api.resources(
                type="upload",
                prefix="investor_reports/",
                resource_type=resource_type,
                max_results=100,
            )
            _collect(result.get("resources", []), resource_type)
        except Exception as exc:
            print(f"Cloudinary list ({resource_type}) failed: {exc}")

    # Also query by asset_folder for Cloudinary accounts in Dynamic Folder Mode.
    try:
        if hasattr(cloudinary.api, "resources_by_asset_folder"):
            folder_result = cloudinary.api.resources_by_asset_folder(
                "investor_reports",
                max_results=100,
            )
            _collect(folder_result.get("resources", []))
    except Exception as exc:
        print(f"Cloudinary asset_folder list failed: {exc}")

    result_files = list(files_by_name.values())
    _pdf_list_cache["files"] = result_files
    _pdf_list_cache["expires_at"] = time.monotonic() + _PDF_CACHE_TTL_SECONDS
    return result_files


def download_pdf(cloud_url: str, dest_path: str | Path) -> Path:
    """Download a PDF from Cloudinary to a local destination path."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(cloud_url, str(target))
    return target
