import os
import re
import time
import urllib.request
from html import unescape
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SCHOOL_NAMING_POLICY_URL = (
    "https://www.ontario.ca/document/education-ontario-policy-and-program-direction/school-naming-policy"
)
OUTPUT_DIR = Path("policies")
OUTPUT_FILENAME = "Ontario School Naming Policy (July 2026, rev Nov 2026).txt"
DEFAULT_STORE_NAME = "fileSearchStores/public-policy-demo-store-fv9asdpg4gcz"


def html_to_text(raw_html: str) -> str:
    cleaned = re.sub(
        r"<(script|style|nav|header|footer)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.S | re.I,
    )
    cleaned = re.sub(r"<(br|p|div|li|tr|h[1-6])[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def download_school_naming_policy(
    url: str = SCHOOL_NAMING_POLICY_URL,
    output_dir: Path = OUTPUT_DIR,
    filename: str = OUTPUT_FILENAME,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_html = resp.read().decode("utf-8", errors="replace")

    body_text = html_to_text(raw_html)
    header = (
        f"Source: {url}\n"
        "Title: School Naming Policy (Requirement under Section 174 of the Education Act)\n"
        "Issued: July 30, 2026 | Updated: November 9, 2026 | Regulation: O. Reg. 244/26\n"
        "--------------------------------------------------------------------------------\n"
    )
    out_path.write_text(header + body_text + "\n", encoding="utf-8")
    return out_path


def upload_to_file_search_store(file_path: Path, store_name: str) -> None:
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise FileNotFoundError(f"File missing or empty: {file_path}")

    client = genai.Client()
    operation = client.file_search_stores.upload_to_file_search_store(
        file=str(file_path),
        file_search_store_name=store_name,
        config=types.UploadToFileSearchStoreConfig(
            display_name=file_path.name,
        ),
    )

    while not operation.done:
        time.sleep(2)
        operation = client.operations.get(operation)

    if getattr(operation, "error", None):
        raise RuntimeError(f"Upload failed: {operation.error}")


def main() -> None:
    store_name = (
        os.getenv("POLICY_STORE_NAME")
        or os.getenv("AUDIT_STORE_NAME")
        or os.getenv("PUBLIC_STORE_NAME")
        or DEFAULT_STORE_NAME
    )
    saved_path = download_school_naming_policy()
    print(f"Saved: {saved_path}")
    upload_to_file_search_store(saved_path, store_name)
    print(f"Uploaded {saved_path.name} to {store_name}")


if __name__ == "__main__":
    main()