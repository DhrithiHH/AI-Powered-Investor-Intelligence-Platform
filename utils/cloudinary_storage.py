import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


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

    # Clean filename for public_id (remove .pdf extension as Cloudinary appends raw format)
    stem_name = Path(filename).stem

    response = cloudinary.uploader.upload(
        file_path,
        resource_type="raw",
        folder="investor_reports",
        public_id=f"{stem_name}.pdf",
        overwrite=True,
    )

    return response.get("secure_url")
