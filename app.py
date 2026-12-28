from pathlib import Path
from typing import Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn

BASE_DIR = Path(__file__).resolve().parent

ELIGIBILITY_CSV = BASE_DIR / "Eligibility.csv"
ML_OUTPUT_CSV = BASE_DIR / "ML_output.csv"
BLOCKED_USERS_CSV = BASE_DIR / "Blocked_user_2026_12_16.csv"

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


def clean_str(val: object) -> str:
    if val is None:
        return ""
    s = str(val).replace("\xa0", "").replace("\u200b", "").strip()
    return "" if s.lower() == "nan" else s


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
        str(c).replace("\xa0", "").strip().lower().replace(" ", "_")
        for c in df.columns
    ]
    return df


def load_flexible_table(path: Path, expected_second_col: str) -> pd.DataFrame:
    """Loads CSV, TSV, or whitespace-delimited files safely."""
    try:
        df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(path, dtype=str, sep=r"\s+", engine="python")

    df = normalize_columns(df)

    # Handle case where a file has no header row and first column looks like a UserId
    if len(df.columns) >= 2:
        first_col_name = df.columns[0]
        if first_col_name not in {"userid", "user_id"} and first_col_name.isdigit():
            df_no_hdr = pd.read_csv(
                path, dtype=str, header=None, sep=None, engine="python"
            )
            if len(df_no_hdr.columns) >= 2:
                df_no_hdr.columns = ["userid", expected_second_col] + [
                    f"col_{i}" for i in range(2, len(df_no_hdr.columns))
                ]
                return df_no_hdr

    return df


def format_reason_rule(raw_reason: str) -> tuple[str, str]:
    key = raw_reason.strip().lower()
    if key in BLOCKER_RULE_DEFS:
        return BLOCKER_RULE_DEFS[key]
    pretty = raw_reason.strip().replace("_", " ")
    return (pretty, raw_reason.strip())


class EligibilityStore:
    def __init__(
        self,
        eligibility_path: Path = ELIGIBILITY_CSV,
        ml_path: Path = ML_OUTPUT_CSV,
        blocked_path: Path = BLOCKED_USERS_CSV,
    ) -> None:
        self.eligibility_path = eligibility_path
        self.ml_path = ml_path
        self.blocked_path = blocked_path
        self.eligibility_map: dict[str, str] = {}
        self.ml_map: dict[str, str] = {}
        self.blocked_map: dict[str, list[str]] = {}
        self.all_seen_reasons: list[str] = []
        self._mtimes: tuple[Optional[float], Optional[float], Optional[float]] = (
            None,
            None,
            None,
        )
        self.reload()

    def _current_mtimes(self) -> tuple[Optional[float], Optional[float], Optional[float]]:
        paths = (self.eligibility_path, self.ml_path, self.blocked_path)
        return tuple(p.stat().st_mtime if p.exists() else None for p in paths)

    def ensure_fresh(self) -> None:
        if self._current_mtimes() != self._mtimes:
            self.reload()

    def reload(self) -> dict[str, int]:
        elig_map: dict[str, str] = {}
        if self.eligibility_path.exists():
            df_elig = load_flexible_table(self.eligibility_path, "eligibility")
            if len(df_elig.columns) >= 2:
                uid_col = (
                    "userid"
                    if "userid" in df_elig.columns
                    else ("user_id" if "user_id" in df_elig.columns else df_elig.columns[0])
                )
                status_col = (
                    "eligibility"
                    if "eligibility" in df_elig.columns
                    else df_elig.columns[1]
                )
                for uid, status in zip(
                    clean_series(df_elig[uid_col]), clean_series(df_elig[status_col])
                ):
                    u = clean_str(uid)
                    st = clean_str(status)
                    if u:
                        elig_map[u] = st

        ml_map: dict[str, str] = {}
        if self.ml_path.exists():
            df_ml = load_flexible_table(self.ml_path, "ftd_ead_segment")
            if len(df_ml.columns) >= 2:
                uid_col = (
                    "userid"
                    if "userid" in df_ml.columns
                    else ("user_id" if "user_id" in df_ml.columns else df_ml.columns[0])
                )
                seg_col = (
                    "ftd_ead_segment"
                    if "ftd_ead_segment" in df_ml.columns
                    else df_ml.columns[1]
                )
                for uid, seg in zip(
                    clean_series(df_ml[uid_col]), clean_series(df_ml[seg_col])
                ):
                    u = clean_str(uid)
                    sg = clean_str(seg)
                    if u:
                        ml_map[u] = sg

        blocked_map: dict[str, list[str]] = {}
        seen_reasons: list[str] = []
        if self.blocked_path.exists():
            df_blk = load_flexible_table(self.blocked_path, "reason")
            if len(df_blk.columns) >= 2:
                uid_col = (
                    "userid"
                    if "userid" in df_blk.columns
                    else ("user_id" if "user_id" in df_blk.columns else df_blk.columns[0])
                )
                reason_col = (
                    "reason" if "reason" in df_blk.columns else df_blk.columns[1]
                )
                for uid, reason in zip(
                    clean_series(df_blk[uid_col]), clean_series(df_blk[reason_col])
                ):
                    u = clean_str(uid)
                    rs = clean_str(reason)
                    if u and rs:
                        r_list = blocked_map.setdefault(u, [])
                        if rs not in r_list:
                            r_list.append(rs)
                        if rs not in seen_reasons:
                            seen_reasons.append(rs)

        self.eligibility_map = elig_map
        self.ml_map = ml_map
        self.blocked_map = blocked_map
        self.all_seen_reasons = seen_reasons
        self._mtimes = self._current_mtimes()
        return {
            "eligibility_count": len(self.eligibility_map),
            "ml_count": len(self.ml_map),
            "blocked_users_count": len(self.blocked_map),
        }

    def _build_rule_checks(self, uid: str) -> tuple[list[dict], list[str]]:
        # Step 2: ML check
        ml_seg = self.ml_map.get(uid)
        if ml_seg:
            ml_failed = ml_seg.lower() == "reject"
            ml_rule = {
                "title": "ML check",
                "subtitle": f"Value: {ml_seg}",
                "detail": (
                    "ML rejected (FTD_EAD_Segment = REJECT)"
                    if ml_failed
                    else f"ML accepted (FTD_EAD_Segment = {ml_seg})"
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

        rule_checks: list[dict] = [ml_rule]
        failing_names: list[str] = ["ML check"] if ml_failed else []

        # Step 3: Blocker query
        user_reasons = self.blocked_map.get(uid, [])
        failed_reasons_set = {r.strip().lower() for r in user_reasons}

        ordered_raw_reasons: list[str] = []
        for r in self.all_seen_reasons:
            if r not in ordered_raw_reasons:
                ordered_raw_reasons.append(r)
        for r in user_reasons:
            if r not in ordered_raw_reasons:
                ordered_raw_reasons.append(r)

        seen_titles: set[str] = set()
        for raw_r in ordered_raw_reasons:
            title, detail = format_reason_rule(raw_r)
            if title in seen_titles:
                continue
            seen_titles.add(title)
            is_fail = raw_r.strip().lower() in failed_reasons_set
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

    def evaluate_user(self, raw_userid: str) -> dict:
        self.ensure_fresh()
        uid = clean_str(raw_userid)
        if not uid:
            raise HTTPException(status_code=400, detail="User ID is required.")

        elig_raw = self.eligibility_map.get(uid)
        ml_seg = self.ml_map.get(uid)
        user_reasons = self.blocked_map.get(uid, [])

        in_any_file = (
            elig_raw is not None or ml_seg is not None or len(user_reasons) > 0
        )
        if not in_any_file:
            return {
                "userid": uid,
                "found": False,
                "eligible": False,
                "headline": f"User {uid} not found",
                "failing_summary": "No record found in Eligibility, ML output, or Blocked users CSVs.",
                "rule_checks": [],
            }

        # Step 1: Check eligibility first; if eligible, return eligible immediately
        norm_elig = elig_raw.lower().replace("_", " ") if elig_raw else ""
        if norm_elig == "eligible":
            return {
                "userid": uid,
                "found": True,
                "eligible": True,
                "headline": f"User {uid} is eligible",
                "failing_summary": None,
                "rule_checks": [],
            }

        # Not eligible (or not listed as eligible): Step 2 (ML) -> Step 3 (Blocker query)
        rule_checks, failing_names = self._build_rule_checks(uid)

        is_not_eligible_in_csv = norm_elig in {"not eligible", "ineligible"}
        if is_not_eligible_in_csv or failing_names:
            summary_items = list(failing_names)
            if not summary_items and is_not_eligible_in_csv:
                summary_items.append("Eligibility status (Not eligible)")
            return {
                "userid": uid,
                "found": True,
                "eligible": False,
                "headline": f"User {uid} is not eligible",
                "failing_summary": "Failing: " + ", ".join(summary_items),
                "rule_checks": rule_checks,
            }

        return {
            "userid": uid,
            "found": True,
            "eligible": True,
            "headline": f"User {uid} is eligible",
            "failing_summary": None,
            "rule_checks": rule_checks,
        }


app = FastAPI(title="EXI underwriting assistant")
store = EligibilityStore()


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EXI underwriting assistant</title>
  <style>
    :root {
      --bg-page: #0d1112;
      --bg-card: #14191a;
      --bg-input: #14191a;
      --border: #273032;
      --text-primary: #f1f5f9;
      --text-muted: #94a3b8;
      --accent: #6ee7b7;
      --accent-hover: #5eead4;
      --accent-text: #06281e;
      --fail-bg: rgba(127, 29, 29, 0.34);
      --fail-border: rgba(248, 113, 113, 0.25);
      --fail-title: #fca5a5;
      --fail-sub: #fca5a5;
      --fail-badge: #f87171;
      --pass-badge: #4ade80;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg-page);
      color: var(--text-primary);
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      padding: 40px 24px 64px;
    }

    .container {
      max-width: 980px;
      margin: 0 auto;
    }

    h1 {
      margin: 0 0 8px;
      font-size: 2rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }

    .subtitle {
      margin: 0 0 28px;
      font-size: 1rem;
      color: var(--text-muted);
    }

    .search-form {
      display: flex;
      gap: 14px;
      align-items: center;
      margin-bottom: 24px;
    }

    .uid-input {
      flex: 1;
      height: 54px;
      padding: 0 18px;
      font-size: 1.05rem;
      color: var(--text-primary);
      background: var(--bg-input);
      border: 1px solid var(--border);
      border-radius: 10px;
      outline: none;
      transition: border-color 0.15s ease;
    }

    .uid-input:focus {
      border-color: var(--accent);
    }

    .check-btn {
      height: 54px;
      padding: 0 26px;
      font-size: 1rem;
      font-weight: 600;
      color: var(--accent-text);
      background: var(--accent);
      border: none;
      border-radius: 10px;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.15s ease;
    }

    .check-btn:hover {
      background: var(--accent-hover);
    }

    .banner {
      display: none;
      padding: 20px 24px;
      border-radius: 12px;
      margin-bottom: 24px;
      border: 1px solid transparent;
    }

    .banner.not-eligible {
      display: block;
      background: var(--fail-bg);
      border-color: var(--fail-border);
    }

    .banner.eligible {
      display: block;
      background: rgba(6, 78, 59, 0.35);
      border-color: rgba(74, 222, 128, 0.3);
    }

    .banner.not-found {
      display: block;
      background: rgba(120, 53, 15, 0.32);
      border-color: rgba(251, 191, 36, 0.3);
    }

    .banner-title {
      font-size: 1.35rem;
      font-weight: 700;
      margin: 0;
    }

    .banner.not-eligible .banner-title {
      color: var(--fail-title);
    }

    .banner.eligible .banner-title {
      color: #86efac;
    }

    .banner.not-found .banner-title {
      color: #fde68a;
    }

    .banner-sub {
      margin-top: 6px;
      font-size: 1rem;
    }

    .banner.not-eligible .banner-sub {
      color: var(--fail-sub);
    }

    .banner.eligible .banner-sub {
      color: #bbf7d0;
    }

    .banner.not-found .banner-sub {
      color: #fcd34d;
    }

    .rules-card {
      display: none;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }

    .rules-card.visible {
      display: block;
    }

    .rules-header {
      padding: 18px 24px;
      font-size: 1.15rem;
      font-weight: 600;
      border-bottom: 1px solid var(--border);
      color: var(--text-primary);
    }

    .rule-row {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
    }

    .rule-row:last-child {
      border-bottom: none;
    }

    .rule-title {
      font-size: 1.05rem;
      font-weight: 500;
      color: var(--text-primary);
    }

    .rule-meta {
      margin-top: 4px;
      font-size: 0.94rem;
      color: var(--text-muted);
      line-height: 1.45;
    }

    .badge-fail {
      font-size: 1rem;
      font-weight: 600;
      color: var(--fail-badge);
      flex-shrink: 0;
    }

    .badge-pass {
      font-size: 1rem;
      font-weight: 600;
      color: var(--pass-badge);
      flex-shrink: 0;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>EXI underwriting assistant</h1>
    <p class="subtitle">Enter a user ID to see eligibility and the limit, or the exact rule that is failing.</p>

    <form id="lookupForm" class="search-form">
      <input
        id="useridInput"
        class="uid-input"
        type="text"
        placeholder="Enter user ID"
        autocomplete="off"
        required
      />
      <button type="submit" class="check-btn">Check user</button>
    </form>

    <div id="banner" class="banner">
      <div id="bannerTitle" class="banner-title"></div>
      <div id="bannerSub" class="banner-sub"></div>
    </div>

    <div id="rulesCard" class="rules-card">
      <div class="rules-header">Rule checks</div>
      <div id="rulesList"></div>
    </div>
  </div>

  <script>
    const form = document.getElementById("lookupForm");
    const input = document.getElementById("useridInput");
    const banner = document.getElementById("banner");
    const bannerTitle = document.getElementById("bannerTitle");
    const bannerSub = document.getElementById("bannerSub");
    const rulesCard = document.getElementById("rulesCard");
    const rulesList = document.getElementById("rulesList");

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const uid = input.value.trim();
      if (!uid) return;

      const res = await fetch(`/api/eligibility/${encodeURIComponent(uid)}`);
      const data = await res.json();

      banner.className = "banner";
      bannerSub.textContent = "";
      rulesList.innerHTML = "";
      rulesCard.className = "rules-card";

      if (!res.ok) {
        banner.classList.add("not-found");
        bannerTitle.textContent = "Error";
        bannerSub.textContent = data.detail || "Unable to check user.";
        return;
      }

      if (!data.found) {
        banner.classList.add("not-found");
        bannerTitle.textContent = data.headline;
        bannerSub.textContent = data.failing_summary || "";
        return;
      }

      if (data.eligible) {
        banner.classList.add("eligible");
        bannerTitle.textContent = data.headline;
      } else {
        banner.classList.add("not-eligible");
        bannerTitle.textContent = data.headline;
        if (data.failing_summary) {
          bannerSub.textContent = data.failing_summary;
        }
      }

      if (Array.isArray(data.rule_checks) && data.rule_checks.length > 0) {
        rulesCard.classList.add("visible");
        rulesList.innerHTML = data.rule_checks
          .map((rule) => {
            const lines = [];
            if (rule.subtitle) lines.push(`<div>${escapeHtml(rule.subtitle)}</div>`);
            if (rule.detail) lines.push(`<div>${escapeHtml(rule.detail)}</div>`);
            const badgeClass = rule.passed ? "badge-pass" : "badge-fail";
            const badgeText = rule.passed ? "Pass" : "Fail";
            return `
              <div class="rule-row">
                <div>
                  <div class="rule-title">${escapeHtml(rule.title)}</div>
                  ${lines.length ? `<div class="rule-meta">${lines.join("")}</div>` : ""}
                </div>
                <div class="${badgeClass}">${badgeText}</div>
              </div>
            `;
          })
          .join("");
      }
    });
  </script>
</body>
</html>
"""


@app.get("/api/eligibility/{userid}")
def get_eligibility(userid: str) -> dict:
    return store.evaluate_user(userid)


if __name__ == "__main__":
    print("Starting server on http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)