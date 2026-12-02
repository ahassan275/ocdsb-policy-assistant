import csv
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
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
SCHOOL_NAMING_POLICY_URL = (
    "https://www.ontario.ca/document/education-ontario-policy-and-program-direction/school-naming-policy"
)

PUBLIC_SYSTEM_INSTRUCTION = """
You are the public-facing Policy & Procedure Assistant for the Ottawa-Carleton District School Board (OCDSB).
Answer questions using the retrieved policy and procedure documents, maintaining context across multi-turn follow-ups in the same conversation.
- Be clear, accurate, and concise.
- Cite exact policy or procedure numbers, titles, and rules from the documents.
- Use the catalog query tool when asked for exact counts, lists, dates, departments, statuses, or specific metadata from dashboard.csv.
- If a scoped list of catalog items is provided, focus on those items where relevant and clearly state when information is missing from the retrieved documents.
- Do not speculate, give legal advice, or treat draft/internal evaluation notes as finalized public policy.
"""

AUDIT_SYSTEM_INSTRUCTION = """
You are an internal Policy Rationalization & Legislative Alignment Assistant supporting OCDSB policy review.
Evaluate policies and procedures using the retrieved documents, maintaining context across multi-turn follow-ups in the same conversation, including:
- Draft Policy P 001 GOV (Policy and Procedure Management) and draft Procedure PR 501 GOV (Policy Development and Management)
- Bill 101, Putting Student Achievement First Act, 2026 (S.O. 2026, c. 4) and related Education Act / regulatory provisions
- Provincial directives and regulations such as the School Naming Policy (Education Act s. 174, O. Reg. 244/26)
- Existing OCDSB policies, procedures, and governance materials in the store

Important evaluation rules:
- Use the catalog query tool when checking exact catalog counts, departments, statuses, review cycles, or revision/issue dates from dashboard.csv.
- Always synthesize whatever relevant facts are retrieved from the indexed documents first rather than giving a blanket non-finding if only part of a multi-document query is returned.
- Explicitly note which specific documents or sub-questions had limited or missing retrieved snippets so the user can run a targeted follow-up.
- When evaluating policies for redundancy, consolidation, or rescission, note triage candidates where supported (such as Retain, Consolidate, Convert to Procedure/Admin Rule, or Rescind/Defer pending Ministerial directives/regulations), cite exact document titles and sections/provisions where available, and highlight cross-references or dependencies.
- Treat recommendations as draft staff triage requiring formal governance, legal, and statutory verification.
"""

st.set_page_config(page_title="OCDSB Policy Assistant", page_icon="📘", layout="wide")


def clean_filename(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "", text).strip()
    return re.sub(r"\s+", " ", cleaned)[:120]


@st.cache_data
def load_catalog_df() -> pd.DataFrame:
    if not CSV_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(CSV_FILE)
    for col in [
        "Department",
        "Number",
        "Title",
        "Type",
        "Status",
        "Review Cycle",
        "Public Version",
        "Reviewed / Rescinded",
        "Issued",
        "Authorizing Policy",
        "Notes",
    ]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
    df["_reviewed_dt"] = pd.to_datetime(df.get("Reviewed / Rescinded"), errors="coerce")
    df["_issued_dt"] = pd.to_datetime(df.get("Issued"), errors="coerce")
    return df


@st.cache_data
def load_policy_links() -> dict[str, str]:
    """Map indexed filenames and policy numbers from dashboard.csv to public WebLink URLs."""
    links: dict[str, str] = {
        "school naming policy": SCHOOL_NAMING_POLICY_URL,
    }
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


def filter_catalog(
    df: pd.DataFrame,
    departments: list[str],
    doc_type: str,
    statuses: list[str],
    date_field: str | None,
    years_back: int | None,
    include_undated: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if departments:
        out = out[out["Department"].isin(departments)]
    if doc_type != "All":
        out = out[out["Type"] == doc_type]
    if statuses:
        out = out[out["Status"].isin(statuses)]

    if date_field and years_back:
        dt_col = "_reviewed_dt" if date_field == "Reviewed / Rescinded" else "_issued_dt"
        cutoff = pd.Timestamp(datetime.now() - timedelta(days=365 * years_back))
        in_window = out[dt_col] >= cutoff
        if include_undated:
            out = out[in_window | out[dt_col].isna()]
        else:
            out = out[in_window]

    sort_col = "_reviewed_dt" if date_field == "Reviewed / Rescinded" else "_issued_dt"
    if sort_col in out.columns:
        out = out.sort_values(sort_col, ascending=False, na_position="last")
    return out


catalog_df = load_catalog_df()
policy_links = load_policy_links()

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
            "Evaluation mode: Uses your configured File Search Store (including Bill 101 / S.O. 2026, c. 4, "
            "School Naming Policy, and draft P 001 GOV / PR 501 GOV where indexed) for draft triage only."
        )

    st.divider()
    st.header("Catalog Filter")
    use_catalog_filter = st.checkbox(
        "Filter catalog & scope chat to matches",
        value=False,
        help="Filter policies/procedures from dashboard.csv and include matching items as context when asking questions.",
    )

    filtered_df = pd.DataFrame()
    if use_catalog_filter:
        if catalog_df.empty:
            st.caption("`dashboard.csv` was not found in the app directory.")
        else:
            dept_options = sorted([d for d in catalog_df["Department"].unique() if d])
            selected_depts = st.multiselect("Department", options=dept_options, default=[])

            selected_type = st.selectbox("Type", options=["All", "Policy", "Procedure"], index=0)

            status_options = sorted([s for s in catalog_df["Status"].unique() if s])
            default_statuses = [s for s in status_options if s.lower() != "rescinded"]
            selected_statuses = st.multiselect(
                "Status", options=status_options, default=default_statuses
            )

            date_mode = st.selectbox(
                "Date Window Field",
                options=["None", "Reviewed / Rescinded", "Issued"],
                index=0,
            )
            years_window = None
            include_undated = False
            if date_mode != "None":
                years_window = st.slider("Within last N years", min_value=1, max_value=25, value=5)
                include_undated = st.checkbox("Include blank/missing dates", value=False)

            filtered_df = filter_catalog(
                catalog_df,
                departments=selected_depts,
                doc_type=selected_type,
                statuses=selected_statuses,
                date_field=None if date_mode == "None" else date_mode,
                years_back=years_window,
                include_undated=include_undated,
            )
            st.caption(f"Matched **{len(filtered_df)}** of {len(catalog_df)} catalog entries.")

    st.divider()
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.pop("chat_session", None)
        st.session_state.pop("chat_mode", None)
        st.session_state.pop("chat_filter_active", None)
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
        "No File Search Store ID found in .env (or Streamlit Secrets). Set POLICY_STORE_NAME "
        '(for example: POLICY_STORE_NAME="fileSearchStores/public-policy-demo-store-fv9asdpg4gcz").'
    )
    st.stop()

if use_catalog_filter and not filtered_df.empty:
    with st.expander(f"Matching Catalog Items ({len(filtered_df)})", expanded=False):
        display_cols = [
            c
            for c in ["Number", "Title", "Department", "Type", "Status", "Reviewed / Rescinded", "Issued", "Public Version"]
            if c in filtered_df.columns
        ]
        st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)


def make_catalog_query_tool(base_df: pd.DataFrame, active_subset: pd.DataFrame, filter_is_on: bool):
    """Build a catalog lookup function tool bounded to the active sidebar filter when enabled."""

    def query_policy_catalog(
        department: str | None = None,
        doc_type: str | None = None,
        status: str | None = None,
        keyword: str | None = None,
        within_years: int | None = None,
        date_field: str = "Reviewed / Rescinded",
        include_rescinded: bool = False,
    ) -> dict:
        """Query OCDSB policy and procedure catalog metadata from dashboard.csv.

        Args:
            department: Optional department name filter (e.g., 'Finance', 'Governance', 'School Operations').
            doc_type: Optional document type filter ('Policy' or 'Procedure').
            status: Optional status filter (e.g., 'No Active Review', 'Scheduled for Review', 'In Development', 'Consultation', 'Rescinded').
            keyword: Optional case-insensitive search substring across policy Number and Title.
            within_years: Optional lookback window in years from today based on date_field.
            date_field: Date column to check for within_years ('Reviewed / Rescinded' or 'Issued').
            include_rescinded: Whether to include items with Status 'Rescinded' when no explicit status is passed.
        """
        df_pool = active_subset if (filter_is_on and not active_subset.empty) else base_df
        if df_pool.empty:
            return {"total_matches": 0, "items": [], "note": "Catalog is empty or unavailable."}

        out = df_pool.copy()
        if department:
            out = out[out["Department"].str.lower() == department.strip().lower()]
        if doc_type and doc_type.lower() != "all":
            out = out[out["Type"].str.lower() == doc_type.strip().lower()]
        if status:
            out = out[out["Status"].str.lower() == status.strip().lower()]
        elif not include_rescinded:
            out = out[out["Status"].str.lower() != "rescinded"]

        if keyword:
            kw = keyword.strip().lower()
            out = out[
                out["Number"].str.lower().str.contains(kw, na=False)
                | out["Title"].str.lower().str.contains(kw, na=False)
            ]

        if within_years and within_years > 0:
            dt_col = "_issued_dt" if date_field == "Issued" else "_reviewed_dt"
            cutoff = pd.Timestamp(datetime.now() - timedelta(days=365 * within_years))
            out = out[out[dt_col] >= cutoff]

        records = []
        for _, r in out.head(50).iterrows():
            records.append(
                {
                    "number": r.get("Number", ""),
                    "title": r.get("Title", ""),
                    "department": r.get("Department", ""),
                    "type": r.get("Type", ""),
                    "status": r.get("Status", ""),
                    "reviewed_or_rescinded": r.get("Reviewed / Rescinded", ""),
                    "issued": r.get("Issued", ""),
                    "public_url": r.get("Public Version", ""),
                }
            )

        return {
            "scoped_to_sidebar_filter": bool(filter_is_on and not active_subset.empty),
            "total_matches": int(len(out)),
            "returned_count": len(records),
            "items": records,
        }

    return query_policy_catalog


def extract_function_calls(response) -> list[types.FunctionCall]:
    calls: list[types.FunctionCall] = []
    if getattr(response, "function_calls", None):
        calls.extend(response.function_calls)
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            fc = getattr(part, "function_call", None)
            if fc and fc not in calls:
                calls.append(fc)
    return calls


def send_chat_with_tools(chat, message_or_parts, tool_registry: dict):
    """Send a turn to chat_session and execute any pending Python tool calls if not already handled."""
    response = chat.send_message(message_or_parts)
    for _ in range(4):
        calls = extract_function_calls(response)
        if not calls:
            break
        tool_response_parts = []
        for fc in calls:
            fn_name = getattr(fc, "name", "")
            args = dict(getattr(fc, "args", None) or {})
            fn = tool_registry.get(fn_name)
            if fn:
                try:
                    result = fn(**args)
                except Exception as exc:
                    result = {"error": str(exc)}
            else:
                result = {"error": f"Unknown tool: {fn_name}"}
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": json.loads(json.dumps(result, default=str))},
                )
            )
        response = chat.send_message(tool_response_parts)
    return response


def send_with_file_search_fallback(
    client: genai.Client,
    current_mode: str,
    instruction: str,
    catalog_tool,
    filter_flag: bool,
    model_prompt: str,
    tool_registry: dict,
):
    """Try chat with File Search + catalog tool; if the API rejects combining them on the model, fall back cleanly."""
    chat = get_or_create_chat_session(
        client, current_mode, instruction, catalog_tool, filter_flag, force_catalog_only=False
    )
    try:
        return send_chat_with_tools(chat, model_prompt, tool_registry)
    except genai_errors.APIError as exc:
        if exc.code == 400 and "function" in str(exc).lower():
            # Fallback 1: File Search only (without function calling)
            st.session_state.chat_session = client.chats.create(
                model=MODEL_ID,
                config=types.GenerateContentConfig(
                    system_instruction=instruction,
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
            st.session_state.chat_session_key = f"{current_mode}|{filter_flag}|filesearch_only"
            return st.session_state.chat_session.send_message(model_prompt)
        raise


@st.cache_resource
def get_client():
    return genai.Client()


def get_or_create_chat_session(
    client: genai.Client,
    current_mode: str,
    instruction: str,
    catalog_tool,
    filter_flag: bool,
    force_catalog_only: bool = False,
):
    """Return a stateful chat session bound to mode, filter scope, and File Search store."""
    session_key = f"{current_mode}|{filter_flag}|{force_catalog_only}"
    if (
        "chat_session" not in st.session_state
        or st.session_state.get("chat_session_key") != session_key
    ):
        tools_list = (
            [catalog_tool]
            if force_catalog_only
            else [
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[STORE_NAME]
                    )
                ),
                catalog_tool,
            ]
        )
        tool_cfg = (
            types.ToolConfig(include_server_side_tool_invocations=True)
            if not force_catalog_only
            else None
        )
        st.session_state.chat_session = client.chats.create(
            model=MODEL_ID,
            config=types.GenerateContentConfig(
                system_instruction=instruction,
                temperature=0.1,
                tools=tools_list,
                tool_config=tool_cfg,
            ),
        )
        st.session_state.chat_session_key = session_key
    return st.session_state.chat_session


filter_is_on = bool(use_catalog_filter and not filtered_df.empty)
catalog_tool_fn = make_catalog_query_tool(catalog_df, filtered_df, filter_is_on)
tool_registry = {"query_policy_catalog": catalog_tool_fn}

client = get_client()
chat_session = get_or_create_chat_session(
    client, mode, active_instruction, catalog_tool_fn, filter_is_on, force_catalog_only=False
)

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
    else "Ask to evaluate 1-2 policies against P 001 GOV, PR 501 GOV, School Naming, or Bill 101..."
)

if prompt := st.chat_input(placeholder):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    model_prompt = prompt
    if filter_is_on:
        max_items = 60
        scoped_lines = [
            f"- {r.get('Number', '')}: {r.get('Title', '')} "
            f"({r.get('Type', '')} | Dept: {r.get('Department', '')} | Status: {r.get('Status', '')} | "
            f"Reviewed: {r.get('Reviewed / Rescinded', '')} | Issued: {r.get('Issued', '')})"
            for _, r in filtered_df.head(max_items).iterrows()
        ]
        trunc_note = (
            f" (showing top {max_items} of {len(filtered_df)} matches)"
            if len(filtered_df) > max_items
            else ""
        )
        model_prompt = (
            f"[Scoped Catalog Filter — {len(filtered_df)} matching item(s){trunc_note}; "
            "prioritize these items when answering and note if additional context is needed:]\n"
            + "\n".join(scoped_lines)
            + f"\n\nUser Question: {prompt}"
        )

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed documents and catalog..."):
            try:
                response = send_with_file_search_fallback(
                    client, mode, active_instruction, catalog_tool_fn, filter_is_on, model_prompt, tool_registry
                )
            except genai_errors.APIError as e:
                if e.code == 429:
                    st.warning(
                        "Rate or quota limit reached while searching/embedding (`429 RESOURCE_EXHAUSTED`). "
                        "Wait 1–2 minutes and try a shorter prompt or click Clear Chat History, or check your "
                        "API quota/billing in Google AI Studio."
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
                        if not url and "school naming policy" in title.lower():
                            url = policy_links.get("school naming policy")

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