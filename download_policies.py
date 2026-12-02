import csv
import re
import time
from pathlib import Path
import requests

CSV_FILE = Path("dashboard.csv")
POLICIES_DIR = Path("policies")
POLICIES_DIR.mkdir(exist_ok=True)

# Start with 15 files to test quickly. Set to None to download all active policies.
MAX_FILES = None

# Optional: Filter to one department for a focused demo (e.g., "Finance"), or None for all.
DEPARTMENT_FILTER = None

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def clean_filename(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "", text).strip()
    return re.sub(r"\s+", " ", cleaned)[:120]


def normalize_weblink_url(url: str) -> str:
    url = url.strip()
    if "DocView.aspx?id=" in url:
        return url.replace("DocView.aspx?id=", "ElectronicFile.aspx?docid=")
    return url


def main():
    if not CSV_FILE.exists():
        print("Error: dashboard.csv not found in the project folder.")
        return

    downloaded = 0
    skipped = 0

    with CSV_FILE.open(mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        for row in reader:
            if MAX_FILES and downloaded >= MAX_FILES:
                break

            # Skip rescinded policies
            review_cycle = (row.get("Review Cycle") or "").strip().lower()
            status = (row.get("Status") or "").strip().lower()
            if "rescinded" in review_cycle or "rescinded" in status:
                continue

            # Optional department filter
            dept = (row.get("Department") or "").strip()
            if DEPARTMENT_FILTER and dept.lower() != DEPARTMENT_FILTER.lower():
                continue

            # Get URL from "Public Version" column (fallback to 7th column / Column G)
            url = (row.get("Public Version") or "").strip()
            if not url and len(headers) >= 7:
                url = (row.get(headers[6]) or "").strip()

            if not url.startswith("http"):
                continue

            url = normalize_weblink_url(url)
            number = (row.get("Number") or "").strip()
            title = (row.get("Title") or "Untitled Policy").strip()
            filename = clean_filename(f"{number} - {title}" if number else title) + ".pdf"
            out_path = POLICIES_DIR / filename

            if out_path.exists():
                print(f"[Exists] {filename}")
                downloaded += 1
                continue

            try:
                resp = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
                content_type = resp.headers.get("Content-Type", "").lower()

                if resp.status_code == 200 and "text/html" not in content_type:
                    out_path.write_bytes(resp.content)
                    print(f"[Saved]  {filename} ({len(resp.content) // 1024} KB)")
                    downloaded += 1
                else:
                    print(f"[Skip]   {filename} (status {resp.status_code}, type: {content_type})")
                    skipped += 1
            except Exception as e:
                print(f"[Error]  {filename}: {e}")
                skipped += 1

            time.sleep(0.5)

    print(f"\nFinished! Downloaded: {downloaded} | Skipped/Errors: {skipped}")


if __name__ == "__main__":
    main()