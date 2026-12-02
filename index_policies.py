import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

POLICIES_DIR = Path("policies")
SUPPORTED_EXTS = {".pdf", ".docx", ".doc", ".txt", ".md"}


def main():
    files = sorted(
        f for f in POLICIES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        print("No policy files found in ./policies/. Run download_policies.py first.")
        return

    print(f"Found {len(files)} policy files.")
    print("Creating File Search Store with models/gemini-embedding-2...")
    store = client.file_search_stores.create(
        config={
            "display_name": "Public Policy Demo Store",
            "embedding_model": "models/gemini-embedding-2",
        }
    )
    print(f"Created store: {store.name}\n")

    indexed = 0
    failed = []

    for i, file_path in enumerate(files, start=1):
        if file_path.stat().st_size == 0:
            print(f"[{i}/{len(files)}] Skipped (empty file): {file_path.name}")
            failed.append((file_path.name, "Empty file (0 bytes)"))
            continue

        print(f"[{i}/{len(files)}] Uploading and indexing: {file_path.name} ...")
        try:
            operation = client.file_search_stores.upload_to_file_search_store(
                file=str(file_path),
                file_search_store_name=store.name,
                config={"display_name": file_path.name},
            )
            while not operation.done:
                time.sleep(3)
                operation = client.operations.get(operation)

            print(f"  -> Done: {file_path.name}")
            indexed += 1
        except Exception as e:
            print(f"  -> Failed ({file_path.name}): {e}")
            failed.append((file_path.name, str(e)))

    print("\n" + "=" * 60)
    print(f"Indexing complete! Indexed: {indexed} | Failed/Skipped: {len(failed)}")
    if failed:
        print("\nFiles that were skipped:")
        for name, reason in failed:
            print(f"  - {name}: {reason}")

    print("\nCopy this line into your .env file:")
    print(f'POLICY_STORE_NAME="{store.name}"')


if __name__ == "__main__":
    main()