"""
app.py — Streamlit web app (the UI of Invoice2GST)

Run:  streamlit run app.py

Nothing is stored: invoices live only in st.session_state (server memory) for the
length of the browser session. Refresh the page or press "Clear session" and they are gone.

Flow:
    setup (API key + filing period) -> upload -> Gemini step 1 (text) -> Gemini step 2 (JSON)
    -> review (form / raw text) -> validation panel -> generate GSTR-1 JSON -> download

Layout:
    sidebar : setup, INVOICES list with status dots, tokens + cost estimate
    main    : upload, review (image + form / raw text), validation panel, export
"""

import hashlib
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from domain.gstr1 import build_and_split_gstr1
from domain.invoice import (
    apply_parsed_data, current_items, export_view, is_blank_row, new_invoice, total_tokens,
)
from domain.setup import check_setup
from domain.uqc import UQC_CODES
from domain.validation import validate_invoice
from services.gemini import extract_invoice_from_text, format_error, get_default_model, process_file

load_dotenv()  # local development only: reads GEMINI_API_KEY from .env if present

st.set_page_config(page_title="Invoice2GST", page_icon="🧾", layout="wide")

# Rough cost estimate: Gemini 2.5 Flash blended price per 1M tokens (USD)
COST_PER_1M_TOKENS = 0.15

LINE_COLUMNS = ["description", "hsn_or_sac_code", "quantity", "unit", "taxable_value",
                "gst_rate_percent", "cgst", "sgst", "igst", "cess", "low_confidence"]


# ─── Session state ───────────────────────────────────────────────────────────
def init_state():
    defaults = {"invoices": [], "selected_id": None, "seen_files": [], "export": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_invoice(invoice_id):
    for inv in st.session_state.invoices:
        if inv["id"] == invoice_id:
            return inv
    return None


# ─── Table <-> line items ────────────────────────────────────────────────────
def items_to_dataframe(items):
    """Line item dicts -> table. low_confidence_fields becomes a text column."""
    rows = []
    for item in items:
        row = {k: item.get(k) for k in LINE_COLUMNS if k != "low_confidence"}
        row["low_confidence"] = ", ".join(item.get("low_confidence_fields") or [])
        rows.append(row)
    return pd.DataFrame(rows, columns=LINE_COLUMNS)


def clean_cell(value):
    """NaN / NaT from the table -> None."""
    try:
        if value is None or pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def dataframe_to_items(df):
    """Table -> line item dicts. Fully blank rows are dropped."""
    items = []
    for record in df.to_dict("records"):
        row = {k: clean_cell(v) for k, v in record.items()}
        low_conf_text = row.pop("low_confidence", None) or ""
        row["low_confidence_fields"] = [p.strip() for p in str(low_conf_text).split(",") if p.strip()]
        if is_blank_row(row) and not row["low_confidence_fields"]:
            continue
        for key in ("description", "hsn_or_sac_code"):
            row[key] = "" if row.get(key) is None else str(row[key])
        items.append(row)
    return items


# ─── Actions ─────────────────────────────────────────────────────────────────
def selected_model():
    """The model typed in the sidebar (key='model'), else GEMINI_MODEL from .env, else the default."""
    return (st.session_state.get("model") or "").strip() or get_default_model()


def extract_pending_files(api_key, pending):
    """Run the 2-step pipeline for each new upload and add the result to the session."""
    for uploaded in pending:
        print(f"[app] extracting {uploaded.name}")
        file_bytes = uploaded.getvalue()
        mime = "application/pdf" if uploaded.name.lower().endswith(".pdf") else (uploaded.type or "image/jpeg")

        with st.spinner(f"Gemini is reading {uploaded.name} ..."):
            result = process_file(api_key, file_bytes, mime, selected_model())

        invoice = new_invoice(uploaded.name, file_bytes, mime)
        invoice["file_key"] = f"{uploaded.name}:{uploaded.size}"
        invoice["ocr_text"] = result["ocr_text"]
        invoice["tokens"] = result["tokens"]
        if result["success"]:
            apply_parsed_data(invoice, result["data"])
        else:
            invoice["status"] = "error"
            invoice["extract_error"] = result["error"]

        st.session_state.invoices.append(invoice)
        st.session_state.seen_files.append(invoice["file_key"])
        st.session_state.selected_id = invoice["id"]


def reparse(invoice, api_key, text):
    """Send the (edited) raw text to Gemini again and rebuild the form fields."""
    print(f"[app] re-parsing {invoice['id']}")
    invoice["ocr_text"] = text
    with st.spinner("Gemini is parsing the text ..."):
        result = extract_invoice_from_text(api_key, text, selected_model())
    invoice["tokens"] += result["tokens"]
    if result["success"]:
        apply_parsed_data(invoice, result["data"])
    else:
        invoice["status"] = "error"
        invoice["extract_error"] = format_error(result["error"], result["code"])


# Callbacks: Streamlit runs these BEFORE the script reruns, so they may change widget state.
def remove_selected():
    """Remove the selected invoice. Its file becomes 'new' again, so it can be re-extracted."""
    try:
        selected_id = st.session_state.get("selected_id")
        removed = get_invoice(selected_id)
        print(f"[app] removing invoice {selected_id}")
        st.session_state.invoices = [i for i in st.session_state.invoices if i["id"] != selected_id]
        if removed and removed.get("file_key") in st.session_state.seen_files:
            st.session_state.seen_files.remove(removed["file_key"])
        st.session_state.selected_id = None
    except Exception as err:
        print(f"[app] remove_selected failed: {err}")


def confirm_field(invoice_id, field):
    """The '✓ Confirm' button: the user checked a low-confidence field."""
    try:
        invoice = get_invoice(invoice_id)
        print(f"[app] confirmed low-confidence field {field!r} of {invoice_id}")
        invoice["low_confidence_fields"] = [f for f in invoice["low_confidence_fields"] if f != field]
    except Exception as err:
        print(f"[app] confirm_field failed: {err}")


def uppercase_widget(key):
    """GSTIN boxes: show what the user types in capitals."""
    st.session_state[key] = (st.session_state.get(key) or "").upper()


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.title("🧾 Invoice2GST")
    st.sidebar.caption("Invoices → GSTR-1 offline-tool JSON, using Gemini .")

    st.sidebar.subheader("Setup")
    api_key = st.sidebar.text_input(
        "Gemini API key", type="password", value=os.getenv("GEMINI_API_KEY", ""),
        help="Get one at https://aistudio.google.com/. It is kept in memory for this session only.")
    filing_period = st.sidebar.text_input(
        "Filing period (MMYYYY)", max_chars=6, placeholder="062026").strip()
    st.sidebar.text_input(
        "Gemini model", value=get_default_model(), key="model",
        help="Default comes from GEMINI_MODEL in .env, else gemini-2.5-flash. "
             "Preview models (e.g. gemini-3-flash-preview) can change or disappear.")

    problem = check_setup(api_key, filing_period) if (api_key or filing_period) else "Fill in the setup above."
    if problem:
        st.sidebar.info(problem)
    else:
        st.sidebar.success("Setup OK")

    st.sidebar.divider()
    invoice_slot = st.sidebar.container()  # filled at the end of the run, once validation is known
    st.sidebar.divider()

    tokens = total_tokens(st.session_state.invoices)
    st.sidebar.metric("Tokens used", f"{tokens:,}")
    if tokens > 0:
        cost = tokens / 1_000_000 * COST_PER_1M_TOKENS
        st.sidebar.caption(f"~\\${cost:.5f} estimated (Gemini 2.5 Flash blended price)")

    st.sidebar.warning("Demo notice: invoices are sent to Google Gemini using your key. "
                       "Do not upload real invoices you are not allowed to share.")
    if st.sidebar.button("Clear session"):
        print("[app] clearing session")
        st.session_state.clear()
        st.rerun()

    return api_key, filing_period, problem == "", invoice_slot


def status_of(invoice, invoice_issues):
    """(dot, text) for the invoice list: red = errors, yellow = warnings, green = ready."""
    if invoice["status"] == "error":
        return "❌", "Extract failed"
    errors = sum(1 for i in invoice_issues if i["type"] == "error")
    warnings = sum(1 for i in invoice_issues if i["type"] == "warning")
    if errors:
        return "🔴", f"{errors} error{'s' if errors != 1 else ''}"
    if warnings:
        return "🟡", f"{warnings} warning{'s' if warnings != 1 else ''}"
    return "🟢", "Ready"


def render_invoice_list(invoices, issues_by_invoice):
    """The INVOICES list in the sidebar (needs fresh validation, so it is drawn last)."""
    def label(invoice_id):
        inv = get_invoice(invoice_id)
        dot, text = status_of(inv, issues_by_invoice.get(invoice_id, []))
        return f"{dot} {inv['file_name']} — {text}"

    st.radio(f"INVOICES ({len(invoices)})", [i["id"] for i in invoices], key="selected_id", format_func=label)
    st.button("🗑 Remove selected", on_click=remove_selected)


# ─── Review screens ──────────────────────────────────────────────────────────
def render_image_pane(invoice):
    st.caption(f"🖼️ {invoice['file_name']}")
    if invoice["file_type"] == "pdf":
        st.info("PDF preview is not available. Check the values against the original document.")
    else:
        st.image(invoice["file_bytes"])


def render_raw_text_tab(invoice, api_key, setup_ok):
    version = invoice["editor_version"]
    text = st.text_area("Extracted raw text (edit it if Gemini misread something)",
                        value=invoice["ocr_text"] or "", height=380, key=f"ocr_{invoice['id']}_{version}")
    invoice["ocr_text"] = text
    if st.button("🪄 Re-parse with Gemini", key=f"reparse_{invoice['id']}", disabled=not setup_ok):
        reparse(invoice, api_key, text)
        st.rerun()
    if not setup_ok:
        st.caption("Fill in the setup in the sidebar to enable parsing.")


def text_field(column, invoice, field, label, upper=False):
    """A text box plus an empty slot under it for that field's messages. Returns the slot."""
    key = f"{field}_{invoice['id']}_{invoice['editor_version']}"
    options = {"on_change": uppercase_widget, "args": (key,)} if upper else {}
    with column.container():
        value = st.text_input(label, invoice[field], key=key, **options)
        slot = st.container()
    invoice[field] = value
    return slot


def show_field_messages(invoice, field, slot, issues):
    """Under a field: the 'low confidence + Confirm' line and any validation messages."""
    with slot:
        if field in invoice["low_confidence_fields"]:
            # one button, no st.columns: Streamlit only allows one level of column nesting
            st.button("⚠ Low confidence — click to confirm ✓", key=f"confirm_{invoice['id']}_{field}",
                      on_click=confirm_field, args=(invoice["id"], field))
        for issue in issues:
            if issue["type"] == "error":
                st.caption(f":red[❌ {issue['message']}]")
            else:
                st.caption(f":orange[⚠️ {issue['message']}]")


def render_form_tab(invoice, filing_period, fresh_issues):
    inv_id, version = invoice["id"], invoice["editor_version"]

    # 1. draw the fields (messages are filled in step 3, after the user's edits are known)
    left, right = st.columns(2)
    slots = {}
    slots["seller_gstin"] = text_field(left, invoice, "seller_gstin", "Seller GSTIN", upper=True)
    slots["buyer_gstin"] = text_field(right, invoice, "buyer_gstin", "Buyer GSTIN", upper=True)
    slots["invoice_number"] = text_field(left, invoice, "invoice_number", "Invoice number")
    slots["invoice_date"] = text_field(right, invoice, "invoice_date", "Invoice date (DD-MM-YYYY)")
    slots["place_of_supply_state_code"] = text_field(
        left, invoice, "place_of_supply_state_code", "Place of supply (state code)")
    with right.container():
        invoice["invoice_total_value"] = st.number_input(
            "Invoice total (₹)", value=float(invoice["invoice_total_value"]), step=0.01, format="%.2f",
            key=f"total_{inv_id}_{version}")
        slots["invoice_total_value"] = st.container()

    # 2. the line items table
    st.markdown("**Line items** (edit cells, add rows at the bottom, select a row and press Delete to remove)")
    column_config = {
        "description": st.column_config.TextColumn("Description", default=""),
        "hsn_or_sac_code": st.column_config.TextColumn("HSN/SAC", default=""),
        "quantity": st.column_config.NumberColumn("Qty"),
        "unit": st.column_config.SelectboxColumn("Unit (UQC)", options=[u["code"] for u in UQC_CODES]),
        "taxable_value": st.column_config.NumberColumn("Taxable value", format="%.2f", default=0.0),
        "gst_rate_percent": st.column_config.NumberColumn("GST %", default=0.0),
        "cgst": st.column_config.NumberColumn("CGST", format="%.2f", default=0.0),
        "sgst": st.column_config.NumberColumn("SGST", format="%.2f", default=0.0),
        "igst": st.column_config.NumberColumn("IGST", format="%.2f", default=0.0),
        "cess": st.column_config.NumberColumn("Cess", format="%.2f", default=0.0),
        "low_confidence": st.column_config.TextColumn("⚠️ Unsure fields (clear to confirm)"),
    }
    # The table always starts from the ORIGINAL rows; edits are kept separately (edited_items).
    edited_df = st.data_editor(items_to_dataframe(invoice["line_items"]), column_config=column_config,
                               num_rows="dynamic", hide_index=True, key=f"items_{inv_id}_{version}")
    invoice["edited_items"] = dataframe_to_items(edited_df)

    # 3. now that every edit is known, validate and fill the messages
    issues = validate_invoice(export_view(invoice), filing_period)
    fresh_issues[inv_id] = issues

    for field, slot in slots.items():
        field_issues = [i for i in issues if i["field"] == field and "lineItemIndex" not in i
                        and not i["id"].endswith("_lowconf")]
        show_field_messages(invoice, field, slot, field_issues)

    other = [i for i in issues if not i["id"].endswith("_lowconf")
             and ("lineItemIndex" in i or i["field"] not in slots)]
    if other:
        st.markdown("**Line item & other issues**")
        for issue in other:
            st.caption((":red[❌ " if issue["type"] == "error" else ":orange[⚠️ ") + issue["message"] + "]")


def render_review(invoice, api_key, setup_ok, filing_period, fresh_issues):
    if invoice["status"] == "error" and not invoice["ocr_text"]:
        st.error(f"❌ Extraction failed: {invoice['extract_error']}")
        st.caption("Check your API key and try again, or use a clearer file.")
        return

    image_col, work_col = st.columns([2, 3])
    with image_col:
        render_image_pane(invoice)
    with work_col:
        if invoice["status"] == "error":
            st.error(f"❌ {invoice['extract_error']}")
            st.info("The raw text was read. Fix it below and press Re-parse.")
            render_raw_text_tab(invoice, api_key, setup_ok)
            return
        form_tab, raw_tab = st.tabs(["📋 Form fields", "🔍 Raw text"])
        with form_tab:
            render_form_tab(invoice, filing_period, fresh_issues)
        with raw_tab:
            render_raw_text_tab(invoice, api_key, setup_ok)


# ─── Validation + download ───────────────────────────────────────────────────
def render_validation_panel(issues, names, ready_count):
    errors = [i for i in issues if i["type"] == "error"]
    warnings = [i for i in issues if i["type"] == "warning"]

    header = f"VALIDATION — {len(errors)} error(s), {len(warnings)} warning(s)" if issues else "VALIDATION — ✓ all clear"
    with st.expander(header, expanded=bool(issues)):
        for issue in errors:
            st.error(f"**{names.get(issue['invoiceId'], '?')}** — {issue['message']}", icon="❌")
        for issue in warnings:
            st.warning(f"**{names.get(issue['invoiceId'], '?')}** — {issue['message']}", icon="⚠️")
        if not issues:
            st.success(f"All {ready_count} invoice(s) passed validation. Ready to generate JSON.")

    summary = f"{ready_count} invoice(s) ready"
    if errors:
        summary += f"  ·  ❌ {len(errors)} blocking error{'s' if len(errors) != 1 else ''}"
    if warnings:
        summary += f"  ·  ⚠️ {len(warnings)} warning{'s' if len(warnings) != 1 else ''}"
    st.caption(summary)
    return len(errors)


def render_download(views, filing_period, can_download):
    st.subheader("Export")
    first_seller = next((v["seller_gstin"] for v in views if v["seller_gstin"]), "")
    seller_gstin = st.text_input("Seller GSTIN for the file", value=first_seller, key="export_seller")

    if st.button("⬇ Generate GSTR-1 JSON", disabled=not can_download):
        print("[app] generating GSTR-1 JSON")
        try:
            parts = build_and_split_gstr1(views, seller_gstin, filing_period)
            stamp = hashlib.md5(json.dumps([views, seller_gstin, filing_period], sort_keys=True,
                                           default=str).encode()).hexdigest()
            st.session_state.export = {"parts": parts, "stamp": stamp}
        except Exception as err:
            st.session_state.export = None
            st.error(f"Could not build the JSON: {err}")

    export = st.session_state.export
    if not export:
        return
    stamp_now = hashlib.md5(json.dumps([views, seller_gstin, filing_period], sort_keys=True,
                                       default=str).encode()).hexdigest()
    if export["stamp"] != stamp_now:
        st.info("Invoices changed since the file was generated. Press Generate again.")
        return

    parts = export["parts"]
    if len(parts) > 1:
        st.info(f"Auto-split into {len(parts)} parts because of the 4.5 MB GST portal limit.")
    for n, part in enumerate(parts, start=1):
        name = "invoice2gstr1.json" if len(parts) == 1 else f"invoice2gstr1_part{n}.json"
        st.download_button(f"Download {name}", data=part, file_name=name, mime="application/json", key=f"dl_{n}")


# ─── Page ────────────────────────────────────────────────────────────────────
def main():
    init_state()
    api_key, filing_period, setup_ok, invoice_slot = render_sidebar()

    st.title("Invoice → GSTR-1")

    uploaded_files = st.file_uploader("Upload invoices (JPG, PNG, WEBP or PDF)",
                                      type=["jpg", "jpeg", "png", "webp", "pdf"], accept_multiple_files=True)
    pending = [f for f in uploaded_files if f"{f.name}:{f.size}" not in st.session_state.seen_files]
    if st.button(f"Extract {len(pending)} new invoice(s)", disabled=not (pending and setup_ok)):
        extract_pending_files(api_key, pending)
        st.rerun()
    if pending and not setup_ok:
        st.caption("Complete the setup in the sidebar to start extracting.")

    invoices = st.session_state.invoices
    if not invoices:
        st.info("Upload one or more invoices to begin.")
        return

    # must happen BEFORE the sidebar radio (key='selected_id') is created
    ids = [i["id"] for i in invoices]
    if st.session_state.selected_id not in ids:
        st.session_state.selected_id = ids[0]

    st.divider()
    fresh_issues = {}  # filled by the form tab: validation of the selected invoice AFTER this run's edits
    selected = get_invoice(st.session_state.selected_id)
    if selected:
        render_review(selected, api_key, setup_ok, filing_period, fresh_issues)

    # Validate everything that was extracted successfully
    views = [export_view(i) for i in invoices if i["status"] == "extracted"]
    names = {i["id"]: i["file_name"] for i in invoices}
    issues = []
    for view in views:
        if view["id"] in fresh_issues:
            issues += fresh_issues[view["id"]]
        else:
            issues += validate_invoice(view, filing_period)

    issues_by_invoice = {}
    for issue in issues:
        issues_by_invoice.setdefault(issue["invoiceId"], []).append(issue)

    st.divider()
    error_count = render_validation_panel(issues, names, len(views))
    can_download = bool(views) and error_count == 0 and setup_ok
    render_download(views, filing_period, can_download)

    with invoice_slot:
        render_invoice_list(invoices, issues_by_invoice)


main()
