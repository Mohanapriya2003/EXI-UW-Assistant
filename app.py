from pathlib import Path
from typing import Optional
import html
import re

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="EXI Underwriting Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

ELIGIBILITY_CSV = BASE_DIR / "Eligibility.csv"
ML_OUTPUT_CSV = BASE_DIR / "ML_output.csv"
BLOCKED_USERS_CSV = BASE_DIR / "Blocked_user_2026_12_16.csv"
EXI_DETAILS_XLSX = BASE_DIR / "EXI_latest_logs_2026_12_30.xlsx"


# ---------------------------------------------------------------------
# Blocker rule labels
# ---------------------------------------------------------------------
BLOCKER_RULE_DEFS: dict[str, tuple[str, str]] = {
    "30_dpd": ("30+ DPD blocker", "30+ DPD"),
    "30+ dpd": ("30+ DPD blocker", "30+ DPD"),
    "market blocked": ("Market blocker", "Market Blocker"),
    "risk blocked markets": ("Risk blocked markets", "Risk Blocked Markets"),
    "ram markets blocked": ("RAM markets blocker", "RAM Markets Blocked"),
    "india2 users blocked": ("India2 users blocker", "India2 Users Blocked"),
    "commerce_users": ("Risk blocker (commerce user)", "Commerce Users"),
    "risk_blocker": ("Risk blocker", "Risk Blocker"),
    "reloan-high risk": ("High-risk reloan blocker", "Reloan-High Risk"),
    "discontinue bu": ("Discontinue BU blocker", "Discontinue BU"),
    "discontinue_bu_manual_blocker": (
        "Discontinue BU manual blocker",
        "Discontinue_BU_manual_blocker",
    ),
    "onion users": ("Onion users blocker", "Onion Users"),
    "collection_blocker": ("Collection blocker", "Collection Blocker"),
}


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------
def clean_str(val: object) -> str:
    if val is None:
        return ""
    value = str(val).replace("\xa0", "").replace("\u200b", "").strip()
    return "" if value.lower() in {"nan", "none"} else value




def normalize_user_id(val: object) -> str:
    """Normalize numeric-looking user IDs so 123, 123.0 and '123.0' match."""
    value = clean_str(val).replace(",", "")
    if not value:
        return ""
    # CSV/Excel exports sometimes convert integer IDs to floating-point strings.
    if re.fullmatch(r"\\d+\\.0+", value):
        value = value.split(".", 1)[0]
    return value


def clean_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.replace("\u200b", "", regex=False)
        .str.strip()
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        str(col).replace("\xa0", "").strip().lower().replace(" ", "_")
        for col in df.columns
    ]
    return df


def load_flexible_table(path: Path, expected_second_col: str) -> pd.DataFrame:
    """Load CSV/TSV data and handle files that do not have a header row."""
    if not path.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(path, dtype=str, sep=r"\s+", engine="python")

    df = normalize_columns(df)

    # If the first header looks like a data value, reload without a header.
    if len(df.columns) >= 2:
        first_col_name = df.columns[0]
        known_id_columns = {"user_id", "userid"}
        if first_col_name not in known_id_columns and first_col_name.isdigit():
            df_no_header = pd.read_csv(
                path, dtype=str, header=None, sep=None, engine="python"
            )
            if len(df_no_header.columns) >= 2:
                df_no_header.columns = ["user_id", expected_second_col] + [
                    f"col_{i}" for i in range(2, len(df_no_header.columns))
                ]
                return df_no_header

    return df


def find_id_column(df: pd.DataFrame) -> Optional[str]:
    for candidate in ("user_id", "userid"):
        if candidate in df.columns:
            return candidate
    return df.columns[0] if len(df.columns) else None


def format_reason_rule(raw_reason: str) -> tuple[str, str]:
    key = raw_reason.strip().lower()
    if key in BLOCKER_RULE_DEFS:
        return BLOCKER_RULE_DEFS[key]
    pretty = raw_reason.strip().replace("_", " ")
    return pretty, raw_reason.strip()


# ---------------------------------------------------------------------
# Eligibility data store
# ---------------------------------------------------------------------
class EligibilityStore:
    def __init__(
        self,
        eligibility_path: Path = ELIGIBILITY_CSV,
        ml_path: Path = ML_OUTPUT_CSV,
        blocked_path: Path = BLOCKED_USERS_CSV,
        details_path: Path = EXI_DETAILS_XLSX,
    ) -> None:
        self.eligibility_path = eligibility_path
        self.ml_path = ml_path
        self.blocked_path = blocked_path
        self.details_path = details_path
        self.eligibility_map: dict[str, str] = {}
        self.ml_map: dict[str, str] = {}
        self.blocked_map: dict[str, list[str]] = {}
        self.all_seen_reasons: list[str] = []
        self.details_map: dict[str, dict] = {}
        self._mtimes: tuple = (
            None,
            None,
            None,
        )
        self.reload()

    def _current_mtimes(self):
        paths = (self.eligibility_path, self.ml_path, self.blocked_path, self.details_path)
        return tuple(path.stat().st_mtime if path.exists() else None for path in paths)

    def ensure_fresh(self) -> None:
        if self._current_mtimes() != self._mtimes:
            self.reload()

    def reload(self) -> dict[str, int]:
        eligibility_map: dict[str, str] = {}
        if self.eligibility_path.exists():
            df = load_flexible_table(self.eligibility_path, "eligibility")
            if len(df.columns) >= 2:
                id_col = find_id_column(df)
                status_col = "eligibility" if "eligibility" in df.columns else df.columns[1]
                for user_id, status in zip(
                    clean_series(df[id_col]), clean_series(df[status_col])
                ):
                    key = normalize_user_id(user_id)
                    if key:
                        eligibility_map[key] = clean_str(status)

        ml_map: dict[str, str] = {}
        if self.ml_path.exists():
            df = load_flexible_table(self.ml_path, "ftd_ead_segment")
            if len(df.columns) >= 2:
                id_col = find_id_column(df)
                segment_col = (
                    "ftd_ead_segment"
                    if "ftd_ead_segment" in df.columns
                    else df.columns[1]
                )
                for user_id, segment in zip(
                    clean_series(df[id_col]), clean_series(df[segment_col])
                ):
                    key = normalize_user_id(user_id)
                    if key:
                        ml_map[key] = clean_str(segment)

        blocked_map: dict[str, list[str]] = {}
        seen_reasons: list[str] = []
        if self.blocked_path.exists():
            df = load_flexible_table(self.blocked_path, "reason")
            if len(df.columns) >= 2:
                id_col = find_id_column(df)
                reason_col = "reason" if "reason" in df.columns else df.columns[1]
                for user_id, reason in zip(
                    clean_series(df[id_col]), clean_series(df[reason_col])
                ):
                    key = normalize_user_id(user_id)
                    raw_reason = clean_str(reason)
                    if key and raw_reason:
                        reasons = blocked_map.setdefault(key, [])
                        if raw_reason not in reasons:
                            reasons.append(raw_reason)
                        if raw_reason not in seen_reasons:
                            seen_reasons.append(raw_reason)

        # Load the separate underwriting-details Excel file.
        details_map: dict[str, dict] = {}
        if self.details_path.exists():
            details_df = pd.read_excel(self.details_path, sheet_name="result", dtype={"userid": str})
            details_df = normalize_columns(details_df)
            required_detail_columns = [
                "userid", "last_loan_amount", "eligible_amount", "lender",
                "interest_rate", "processing_fees", "current_dbto", "old_dbto",
            ]
            missing_detail_columns = [
                col for col in required_detail_columns if col not in details_df.columns
            ]
            if missing_detail_columns:
                raise ValueError(
                    "Missing columns in EXI details Excel: " + ", ".join(missing_detail_columns)
                )

            details_df["userid"] = details_df["userid"].map(normalize_user_id)
            # The supplied workbook currently has one row per user (no timestamp column).
            # If duplicates are introduced later, the last row in the workbook is used.
            details_df = details_df.drop_duplicates(subset=["userid"], keep="last")
            for _, row in details_df.iterrows():
                key = clean_str(row["userid"])
                if key:
                    details_map[key] = row[required_detail_columns[1:]].to_dict()

        self.eligibility_map = eligibility_map
        self.ml_map = ml_map
        self.blocked_map = blocked_map
        self.details_map = details_map
        self.all_seen_reasons = seen_reasons
        self._mtimes = self._current_mtimes()

        return {
            "eligibility_count": len(self.eligibility_map),
            "ml_count": len(self.ml_map),
            "blocked_users_count": len(self.blocked_map),
        }

    def _build_rule_checks(self, user_id: str):
        ml_segment = self.ml_map.get(user_id)

        if ml_segment:
            ml_failed = ml_segment.lower() == "reject"
            ml_rule = {
                "title": "ML check",
                "subtitle": f"Value: {ml_segment}",
                "detail": (
                    "ML rejected (FTD_EAD_Segment = REJECT)"
                    if ml_failed
                    else f"ML accepted (FTD_EAD_Segment = {ml_segment})"
                ),
                "passed": not ml_failed,
            }
        else:
            ml_failed = False
            ml_rule = {
                "title": "ML check",
                "subtitle": "Value: N/A",
                "detail": "Not present in ML_output.csv",
                "passed": True,
            }

        rule_checks = [ml_rule]
        failing_names = ["ML check"] if ml_failed else []

        user_reasons = self.blocked_map.get(user_id, [])
        failed_reasons = {reason.strip().lower() for reason in user_reasons}

        ordered_reasons = list(dict.fromkeys(self.all_seen_reasons + user_reasons))
        seen_titles: set[str] = set()

        for raw_reason in ordered_reasons:
            title, detail = format_reason_rule(raw_reason)
            if title in seen_titles:
                continue
            seen_titles.add(title)

            is_fail = raw_reason.strip().lower() in failed_reasons
            rule_checks.append(
                {
                    "title": title,
                    "subtitle": detail,
                    "detail": None,
                    "passed": not is_fail,
                }
            )
            if is_fail and title not in failing_names:
                failing_names.append(title)

        return rule_checks, failing_names

    def evaluate_user(self, raw_user_id: str) -> dict:
        self.ensure_fresh()
        user_id = normalize_user_id(raw_user_id)

        if not user_id:
            raise ValueError("User ID is required.")

        eligibility_raw = self.eligibility_map.get(user_id)
        ml_segment = self.ml_map.get(user_id)
        user_reasons = self.blocked_map.get(user_id, [])

        found_in_data = (
            eligibility_raw is not None
            or ml_segment is not None
            or bool(user_reasons)
        )

        if not found_in_data:
            return {
                "user_id": user_id,
                "found": False,
                "eligible": False,
                "headline": f"User ID {user_id} not found",
                "failing_summary": (
                    "No record found in Eligibility, ML output, or Blocked users CSVs."
                ),
                "rule_checks": [],
            }

        normalized_eligibility = (
            eligibility_raw.lower().replace("_", " ") if eligibility_raw else ""
        )

        if normalized_eligibility == "eligible":
            return {
                "user_id": user_id,
                "found": True,
                "eligible": True,
                "headline": f"User ID {user_id} is eligible",
                "failing_summary": None,
                "rule_checks": [],
                "underwriting_details": self.details_map.get(user_id),
            }

        rule_checks, failing_names = self._build_rule_checks(user_id)
        is_not_eligible = normalized_eligibility in {"not eligible", "ineligible"}

        if is_not_eligible or failing_names:
            summary_items = list(failing_names)
            if not summary_items and is_not_eligible:
                summary_items.append("Eligibility status (Not eligible)")

            return {
                "user_id": user_id,
                "found": True,
                "eligible": False,
                "headline": f"User ID {user_id} is not eligible",
                "failing_summary": "Failing: " + ", ".join(summary_items),
                "rule_checks": rule_checks,
            }

        return {
            "user_id": user_id,
            "found": True,
            "eligible": True,
            "headline": f"User ID {user_id} is eligible",
            "failing_summary": None,
            "rule_checks": rule_checks,
            "underwriting_details": self.details_map.get(user_id),
        }


@st.cache_resource
def get_store() -> EligibilityStore:
    return EligibilityStore()


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #0d1112;
        color: #f1f5f9;
    }
    .block-container {
        max-width: 980px;
        padding-top: 3rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3, p, label {
        color: #f1f5f9;
    }
    .subtitle {
        color: #94a3b8;
        margin-top: -8px;
        margin-bottom: 28px;
    }
    .result-card {
        padding: 20px 24px;
        border-radius: 12px;
        margin: 22px 0;
        border: 1px solid transparent;
    }
    .result-eligible {
        background: rgba(6, 78, 59, 0.35);
        border-color: rgba(74, 222, 128, 0.3);
    }
    .result-ineligible {
        background: rgba(127, 29, 29, 0.34);
        border-color: rgba(248, 113, 113, 0.25);
    }
    .result-notfound {
        background: rgba(120, 53, 15, 0.32);
        border-color: rgba(251, 191, 36, 0.3);
    }
    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .result-eligible .result-title { color: #86efac; }
    .result-ineligible .result-title { color: #fca5a5; }
    .result-notfound .result-title { color: #fde68a; }
    .result-sub { color: #f1f5f9; }
    .rule-card {
        background: #14191a;
        border: 1px solid #273032;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }
    .rule-title {
        color: #f1f5f9;
        font-weight: 600;
        font-size: 1rem;
    }
    .rule-meta {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 5px;
    }
    .pass { color: #4ade80; font-weight: 700; }
    .fail { color: #f87171; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------
st.title("EXI Underwriting Assistant")
st.markdown(
    '<p class="subtitle">Enter a User ID to check eligibility and identify the rule '
    "that is blocking the user.</p>",
    unsafe_allow_html=True,
)

# Verify that the required data files are present before accepting a lookup.
required_files = [ELIGIBILITY_CSV, ML_OUTPUT_CSV, BLOCKED_USERS_CSV]
optional_detail_file_missing = not EXI_DETAILS_XLSX.exists()
missing_files = [path.name for path in required_files if not path.exists()]

if missing_files:
    st.error(
        "The following required CSV file(s) are missing from the GitHub repository: "
        + ", ".join(missing_files)
    )
    st.info(
        "Upload these CSV files to the same repository folder as app.py, "
        "or update the file paths in the code."
    )

user_id_input = st.text_input(
    "User ID",
    placeholder="Enter User ID",
    help="Enter the User ID to run the eligibility checks.",
)

check_clicked = st.button("Check user", type="primary", use_container_width=False)

if check_clicked:
    if not user_id_input.strip():
        st.warning("Please enter a User ID.")
    elif missing_files:
        st.error("Cannot run the eligibility check until the required CSV files are available.")
    else:
        try:
            store = get_store()
            result = store.evaluate_user(user_id_input)

            if not result["found"]:
                result_class = "result-notfound"
            elif result["eligible"]:
                result_class = "result-eligible"
            else:
                result_class = "result-ineligible"

            summary_html = (
                f'<div class="result-sub">{html.escape(result["failing_summary"])}</div>'
                if result.get("failing_summary")
                else ""
            )

            st.markdown(
                f"""
                <div class="result-card {result_class}">
                    <div class="result-title">{html.escape(result["headline"])}</div>
                    {summary_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show detailed underwriting information only for eligible users.
            if result.get("found") and result.get("eligible"):
                st.subheader("Detailed Underwriting Information")
                details = result.get("underwriting_details")
                if details:
                    def display_amount(value):
                        if pd.isna(value) or value == "":
                            return "N/A"
                        try:
                            return f"₹{float(value):,.0f}"
                        except (TypeError, ValueError):
                            return str(value)

                    def display_percent(value):
                        if pd.isna(value) or value == "":
                            return "N/A"
                        try:
                            return f"{float(value) * 100:g}%"
                        except (TypeError, ValueError):
                            return str(value)

                    metric_items = [
                        ("Last Loan Amount", display_amount(details.get("last_loan_amount"))),
                        ("Eligible Amount", display_amount(details.get("eligible_amount"))),
                        ("Lender", clean_str(details.get("lender")) or "N/A"),
                        ("Interest Rate", display_percent(details.get("interest_rate"))),
                        ("Processing Fees", display_percent(details.get("processing_fees"))),
                        ("Current DBTO", display_amount(details.get("current_dbto"))),
                        ("Previous DBTO", display_amount(details.get("old_dbto"))),
                    ]
                    cols = st.columns(3)
                    for index, (label, value) in enumerate(metric_items):
                        with cols[index % 3]:
                            st.metric(label, value)
                else:
                    st.info(
                        "The user is eligible, but no matching underwriting-details record "
                        "was found in EXI_latest_logs_2026_12_30.xlsx."
                    )

            checks = result.get("rule_checks", [])
            if checks:
                st.subheader("Rule checks")
                for check in checks:
                    status_class = "pass" if check["passed"] else "fail"
                    status_text = "PASS" if check["passed"] else "FAIL"
                    detail_parts = [
                        part for part in (check.get("subtitle"), check.get("detail")) if part
                    ]
                    detail_html = "".join(
                        f'<div class="rule-meta">{html.escape(str(part))}</div>'
                        for part in detail_parts
                    )
                    st.markdown(
                        f"""
                        <div class="rule-card">
                            <div style="display:flex;justify-content:space-between;gap:16px;">
                                <div>
                                    <div class="rule-title">{html.escape(str(check["title"]))}</div>
                                    {detail_html}
                                </div>
                                <div class="{status_class}">{status_text}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            elif result["found"] and result["eligible"]:
                st.success("No failing rules were returned for this eligible user.")

        except Exception as exc:
            st.exception(exc)
            st.error("The eligibility check could not be completed. Please review the error above.")
