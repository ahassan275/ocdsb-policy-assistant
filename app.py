import csv
import os
import re
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"  # Fallback: "gemini-3.1-flash-lite"
STORE_NAME = (
    os.getenv("POLICY_STORE_NAME")
    or os.getenv("AUDIT_STORE_NAME")
    or os.getenv("PUBLIC_STORE_NAME")
)
CSV_FILE = Path("dashboard.csv")

PUBLIC_SYSTEM_INSTRUCTION = """
You are the public-facing Policy & Procedure Assistant for the Ottawa-Carleton District School Board (OCDSB).
Answer questions using the retrieved policy and procedure documents.
- Be clear, accurate, and concise.
- Cite exact policy or procedure numbers, titles, and rules from the documents.
- Only state that information is missing if the retrieved documents genuinely do not cover the question.
- Do not speculate, give legal advice, or treat draft/internal evaluation notes as finalized public policy.
"""

AUDIT_SYSTEM_INSTRUCTION = """
You are an internal Policy Rationalization & Legislative Alignment Assistant supporting OCDSB policy review.
Evaluate policies and procedures using the retrieved documents, including:
- Draft Policy P 001 GOV (Policy and Procedure Management) and draft Procedure PR 501 GOV (Policy Development and Management)
- Bill 101, Putting Student Achievement First Act, 2026 (S.O. 2026, c. 4) and related Education Act / regulatory provisions
- Existing OCDSB policies, procedures, and governance materials in the store

Important evaluation rules:
- Always synthesize whatever relevant facts are retrieved from the indexed documents first rather than giving a blanket non-finding if only part of a multi-document query is returned.
- Explicitly note which specific documents or sub-questions had limited or missing retrieved snippets so the user can run a targeted follow-up.
- When evaluating policies for redundancy, consolidation, or rescission, note triage candidates where supported (such as Retain, Consolidate, Convert to Procedure/Admin Rule, or Rescind/Defer pending Ministerial directives/regulations), cite exact document titles and sections/provisions where available, and highlight cross-references or dependencies.
- Treat recommendations as draft staff triage requiring formal governance, legal, and statutory verification.
"""

st.set_page_config(page_title="OCDSB Policy Assistant", page_icon="📘")

with st.sidebar:
    st.header("Assistant Mode")
    mode = st.radio(
        "Select workflow:",
        options=["Public Policy Lookup", "Policy & Bill 101 Evaluation"],
        index=0,
    )
    if mode == "Public Policy Lookup":
        st.info(
            "Public mode: Searches indexed policies/procedures and links to official WebLinks. "
            "Do not enter personal or student information."
        )
    else:
        st.warning(
            "Evaluation mode: Uses your configured File Search Store (including Bill 101 / S.O. 2026, c. 4 "
            "and draft P 001 GOV / PR 501 GOV where indexed) for draft triage only."
        )

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

active_instruction = (
    PUBLIC_SYSTEM_INSTRUCTION
    if mode == "Public Policy Lookup"
    else AUDIT_SYSTEM_INSTRUCTION
)

st.title("📘 OCDSB Policy & Procedure Assistant")
st.caption(
    "Public Policy Finder"
    if mode == "Public Policy Lookup"
    else "Internal Policy Rationalization & Bill 101 Evaluation"
)

if not STORE_NAME:
    st.error(
        "No File Search Store ID found in .env. Set POLICY_STORE_NAME "
        '(for example: POLICY_STORE_NAME="fileSearchStores/public-policy-demo-store-fv9asdpg4gcz").'
    )
    st.stop()


def clean_filename(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "", text).strip()
    return re.sub(r"\s+", " ", cleaned)[:120]


@st.cache_data
def load_policy_links() -> dict[str, str]:
    """Map indexed filenames and policy numbers from dashboard.csv to public WebLink URLs."""
    links: dict[str, str] = {}
    if not CSV_FILE.exists():
        return links

    with CSV_FILE.open(mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        for row in reader:
            url = (row.get("Public Version") or "").strip()
            if not url and len(headers) >= 7:
                url = (row.get(headers[6]) or "").strip()
            if not url.startswith("http"):
                continue

            number = (row.get("Number") or "").strip()
            title = (row.get("Title") or "Untitled Policy").strip()
            base_name = clean_filename(f"{number} - {title}" if number else title)

            links[f"{base_name}.pdf".lower()] = url
            links[base_name.lower()] = url
            if number:
                links[number.lower()] = url

    return links


@st.cache_resource
def get_client():
    return genai.Client()


client = get_client()
policy_links = load_policy_links()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources & Citations"):
                for src in msg["sources"]:
                    st.markdown(f"- {src}")

placeholder = (
    "Ask a question about OCDSB policies and procedures..."
    if mode == "Public Policy Lookup"
    else "Ask to evaluate 1-2 policies against P 001 GOV, PR 501 GOV, or Bill 101..."
)

if prompt := st.chat_input(placeholder):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed documents..."):
            try:
                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=active_instruction,
                        temperature=0.1,
                        tools=[
                            types.Tool(
                                file_search=types.FileSearch(
                                    file_search_store_names=[STORE_NAME]
                                )
                            )
                        ],
                    ),
                )
            except genai_errors.APIError as e:
                if e.code == 429:
                    st.warning(
                        "Rate or quota limit reached while searching/embedding (`429 RESOURCE_EXHAUSTED`). "
                        "Wait 1–2 minutes and try a shorter prompt, or check your API quota/billing in Google AI Studio."
                    )
                    st.stop()
                raise

            answer = response.text or "No response generated."
            st.markdown(answer)

            sources = []
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                grounding = getattr(candidates[0], "grounding_metadata", None)
                chunks = getattr(grounding, "grounding_chunks", None) or []
                seen = set()
                for chunk in chunks:
                    ctx = getattr(chunk, "retrieved_context", None)
                    if ctx:
                        title = (getattr(ctx, "title", None) or "Indexed Document").strip()
                        snippet = (getattr(ctx, "text", None) or "").strip().replace("\n", " ")
                        preview = f' — *"{snippet[:140]}..."*' if snippet else ""

                        url = policy_links.get(title.lower())
                        if not url and title.lower().endswith(".pdf"):
                            url = policy_links.get(title[:-4].lower())
                        if not url:
                            m = re.match(r"^([A-Z]{1,3}\s*\d{3}\s*[A-Z]{2,4})", title, re.IGNORECASE)
                            if m:
                                norm_num = re.sub(r"\s+", " ", m.group(1)).strip().lower()
                                url = policy_links.get(norm_num)

                        display_title = f"[**{title}**]({url})" if url else f"**{title}**"
                        label = f"{display_title}{preview}"

                        if title not in seen:
                            seen.add(title)
                            sources.append(label)

            if sources:
                with st.expander("Sources & Citations"):
                    for src in sources:
                        st.markdown(f"- {src}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )