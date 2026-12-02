import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

STORE_NAME = os.getenv("POLICY_STORE_NAME")

NEW_FILES = [
    Path(r"C:\Users\C64220\policy-chatbot\policies\P 001 GOV - Policy and Procedure Management (nov 2026).pdf"),
    Path(r"C:\Users\C64220\policy-chatbot\policies\PR 501 GOV - Policy Development and Management (nov 2026).pdf"),
    Path(r"C:\Users\C64220\policy-chatbot\policies\Bill 101.pdf"),
]


def main():
    if not STORE_NAME:
        print("Error: POLICY_STORE_NAME is not set in .env.")
        return

    for file_path in NEW_FILES:
        if not file_path.exists():
            print(f"[Missing] {file_path}")
            continue

        print(f"Uploading to {STORE_NAME}: {file_path.name} ...")
        operation = client.file_search_stores.upload_to_file_search_store(
            file=str(file_path),
            file_search_store_name=STORE_NAME,
            config={"display_name": file_path.name},
        )
        while not operation.done:
            time.sleep(3)
            operation = client.operations.get(operation)
        print(f"  -> Indexed: {file_path.name}")


if __name__ == "__main__":
    main()