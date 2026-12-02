import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

STORE_NAME = os.getenv("POLICY_STORE_NAME") or "fileSearchStores/public-policy-demo-store-fv9asdpg4gcz"

store = client.file_search_stores.get(name=STORE_NAME)
print(f"Store: {store.name} ({getattr(store, 'display_name', '')})\n")

docs = list(client.file_search_stores.documents.list(parent=STORE_NAME))
print(f"Total documents in store: {len(docs)}\n")

for doc in docs:
    print(" -", getattr(doc, "display_name", None) or doc.name)