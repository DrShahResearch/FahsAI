import os
from datetime import datetime
from typing import Annotated, Sequence, TypedDict, Dict, Any, List
import pandas as pd
import streamlit as st
import yfinance as yf
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# ==========================================
# 1. SINGLE PAGE CONFIG & STYLES
# ==========================================
st.set_page_config(
    page_title="FahsAI — Shariah Equity Audit Dashboard",
    page_icon="🕌",
    layout="wide",
)

st.markdown("""
<style>
    .status-banner-pass {
        background-color: #219653;
        color: #ffffff;
        padding: 20px 24px;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    .status-banner-fail {
        background-color: #c62828;
        color: #ffffff;
        padding: 20px 24px;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    .status-banner-title {
        font-size: 26px;
        font-weight: 700;
        margin: 0 0 4px 0;
        line-height: 1.2;
    }
    .status-banner-sub {
        font-size: 14px;
        opacity: 0.92;
        margin: 6px 0 0 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-weight: 700;
        font-size: 15px;
        color: #1e293b;
        margin-bottom: 8px;
    }
    .badge-pass {
        background: #dcfce7;
        color: #15803d;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
    }
    .badge-fail {
        background: #fee2e2;
        color: #b91c1c;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
    }
    .kpi-value {
        font-size: 30px;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 12px;
        color: #64748b;
        margin-top: 6px;
    }
    .meta-pill {
        display: inline-block;
        background: #e2e8f0;
        color: #1e293b;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 13px;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 12px;
    }
    .trace-box {
        background-color: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 12px;
        font-family: monospace;
        font-size: 12px;
        max-height: 430px;
        overflow-y: auto;
        white-space: pre-wrap;
        color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. SIDEBAR INPUTS
# ==========================================
with st.sidebar:
    st.markdown("## FahsAI")
    st.caption("Autonomous Shariah Audit Engine")
    st.divider()

    api_key = st.text_input(
        "Gemini API Key",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        type="password",
        help="Enter your Google AI Studio API key.",
    )
    target_ticker = st.text_input("Ticker", value="AAPL").strip().upper()
    filing_period = st.selectbox(
        "Filing Period",
        ["Latest TTM / Most Recent Filing", "Q3 2026", "Q2 2026", "FY 2025"],
    )
    denominator_mode = st.selectbox(
        "Ratio Denominator",
        ["Book Value of Total Assets (BVTA)", "Trailing Market Cap (MVE)"],
    )
    auditor_name = st.text_input("Auditor Name", value="Sarah Johnson")
    run_btn = st.button("Run Full Shariah Screening", type="primary", use_container_width=True)

if not api_key:
    st.warning("Enter your Gemini API Key in the sidebar to run the audit.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

# ==========================================
# 3. STATE & SCHEMAS
# ==========================================
class ScreeningState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], "Execution trace logs"]
    ticker: str
    denominator_mode: str
    financials: Dict[str, Any]
    scholar_insights: str
    impermissible_rev_pct: float
    critic_feedback: str
    screening_status: str

class ScholarAssessment(BaseModel):
    impermissible_revenue_pct: float = Field(
        description="Estimated non-permissible incidental revenue % (0.0 to 100.0)."
    )
    core_business_halal: bool = Field(description="True if core business is permissible.")
    analysis_summary: str = Field(description="Concise 2-sentence Shariah audit summary.")

class CriticDecision(BaseModel):
    screening_status: str = Field(description="Final verdict: 'Approved' or 'Rejected'")
    critic_feedback: str = Field(description="Concise audit verdict rationale.")

def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")

# ==========================================
# 4. AGENT NODES (FAST DETERMINISTIC FLOW)
# ==========================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_yfinance_bundle(ticker: str) -> Dict[str, Any]:
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    bs = stock.balance_sheet
    inc = stock.income_stmt

    total_assets = 0.0
    total_debt = float(info.get("totalDebt", 0) or 0)
    cash_and_equiv = float(info.get("totalCash", 0) or 0)
    receivables = 0.0
    total_revenue = float(info.get("totalRevenue", 0) or 0)
    interest_income = 0.0
    history_rows = []

    if bs is not None and not bs.empty:
        latest_bs = bs.iloc[:, 0]
        total_assets = float(latest_bs.get("Total Assets", 0) or 0)
        if "Total Debt" in latest_bs and pd.notna(latest_bs["Total Debt"]):
            total_debt = float(latest_bs["Total Debt"])
        if "Cash Cash Equivalents And Short Term Investments" in latest_bs and pd.notna(latest_bs["Cash Cash Equivalents And Short Term Investments"]):
            cash_and_equiv = float(latest_bs["Cash Cash Equivalents And Short Term Investments"])
        if "Accounts Receivable" in latest_bs and pd.notna(latest_bs["Accounts Receivable"]):
            receivables = float(latest_bs["Accounts Receivable"])

        for col in list(bs.columns[:4])[::-1]:
            ta = float(bs.loc["Total Assets", col]) if "Total Assets" in bs.index and pd.notna(bs.loc["Total Assets", col]) else total_assets
            td = float(bs.loc["Total Debt", col]) if "Total Debt" in bs.index and pd.notna(bs.loc["Total Debt", col]) else total_debt
            cs = float(bs.loc["Cash Cash Equivalents And Short Term Investments", col]) if "Cash Cash Equivalents And Short Term Investments" in bs.index and pd.notna(bs.loc["Cash Cash Equivalents And Short Term Investments", col]) else cash_and_equiv
            history_rows.append({
                "Period": str(col)[:10],
                "Debt Ratio (%)": round((td / ta) * 100, 2) if ta else 0.0,
                "Cash & Securities (%)": round((cs / ta) * 100, 2) if ta else 0.0,
            })

    if inc is not None and not inc.empty:
        latest_inc = inc.iloc[:, 0]
        if "Total Revenue" in latest_inc and pd.notna(latest_inc["Total Revenue"]):
            total_revenue = float(latest_inc["Total Revenue"])
        if "Interest Income" in latest_inc and pd.notna(latest_inc["Interest Income"]):
            interest_income = float(latest_inc["Interest Income"])

    market_cap = float(info.get("marketCap", 0) or 0)
    if total_assets <= 0:
        total_assets = market_cap if market_cap > 0 else 1.0

    return {
        "company_name": info.get("longName", ticker),
        "sector": info.get("sector", "Technology"),
        "industry": info.get("industry", "Consumer Electronics"),
        "business_summary": (info.get("longBusinessSummary", "") or "")[:900],
        "market_cap": market_cap,
        "total_assets": total_assets,
        "total_debt": total_debt,
        "cash_and_securities": cash_and_equiv,
        "receivables": receivables,
        "total_revenue": total_revenue,
        "interest_income": interest_income,
        "history": history_rows,
    }

def data_ingestion_node(state: ScreeningState) -> Dict[str, Any]:
    ticker = state["ticker"]
    try:
        fin = fetch_yfinance_bundle(ticker)
        msg = f"[{ts()}] DATA_INGESTION_AGENT: Loaded market & balance sheet data for {ticker} ({fin['company_name']})."
    except Exception as e:
        fin = {"error": str(e)}
        msg = f"[{ts()}] DATA_INGESTION_AGENT: Error fetching {ticker}: {e}"
    return {"financials": fin, "messages": [msg]}

def shariah_analyst_node(state: ScreeningState) -> Dict[str, Any]:
    fin = state.get("financials", {})
    if not fin or "error" in fin:
        return {
            "screening_status": "Failed",
            "messages": [f"[{ts()}] SHARIAH_REASONING_AGENT: Missing financial data."],
        }

    use_bvta = "BVTA" in state["denominator_mode"]
    denom = fin["total_assets"] if use_bvta else (fin["market_cap"] or fin["total_assets"])
    denom_label = "Total Assets" if use_bvta else "Market Cap"
    threshold = 30.0 if use_bvta else 33.3

    debt_ratio = (fin["total_debt"] / denom) * 100 if denom else 0.0
    liquidity_ratio = (fin["cash_and_securities"] / denom) * 100 if denom else 0.0
    receivables_ratio = (fin["receivables"] / denom) * 100 if denom else 0.0
    interest_rev_ratio = (fin["interest_income"] / fin["total_revenue"]) * 100 if fin["total_revenue"] else 0.0

    debt_pass = debt_ratio < threshold
    liq_pass = liquidity_ratio < threshold
    status = "Passed" if (debt_pass and liq_pass) else "Failed"

    updated_fin = {
        **fin,
        "denom_label": denom_label,
        "threshold": threshold,
        "debt_ratio": round(debt_ratio, 2),
        "liquidity_ratio": round(liquidity_ratio, 2),
        "receivables_ratio": round(receivables_ratio, 2),
        "interest_rev_ratio": round(interest_rev_ratio, 2),
        "debt_pass": debt_pass,
        "liq_pass": liq_pass,
    }
    return {
        "financials": updated_fin,
        "screening_status": status,
        "messages": [
            f"[{ts()}] RULE_RETRIEVAL_AGENT: Applied AAOIFI Standard No. 21 ({denom_label} < {threshold}%).",
            f"[{ts()}] SHARIAH_REASONING_AGENT: Debt={debt_ratio:.2f}%, Liquidity={liquidity_ratio:.2f}%, Interest/Rev={interest_rev_ratio:.2f}% -> {status}.",
        ],
    }

def rag_scholar_node(state: ScreeningState) -> Dict[str, Any]:
    fin = state.get("financials", {})
    structured_scholar = llm.with_structured_output(ScholarAssessment)
    prompt = f"""
    Audit Shariah sector compliance (<5% non-permissible incidental revenue rule).
    Company: {fin.get('company_name')} | Sector: {fin.get('sector')} | Industry: {fin.get('industry')}
    Interest/Revenue: {fin.get('interest_rev_ratio', 0):.2f}%
    Summary: {fin.get('business_summary', '')}
    """
    res = structured_scholar.invoke(prompt)
    impure = round(max(res.impermissible_revenue_pct, fin.get("interest_rev_ratio", 0.0)), 2)
    return {
        "scholar_insights": res.analysis_summary,
        "impermissible_rev_pct": impure,
        "messages": [
            f"[{ts()}] SHARIAH_SCHOLAR_AGENT: Core Halal={res.core_business_halal}, Impure Revenue={impure:.2f}% (<5.0%)."
        ],
    }

def critic_node(state: ScreeningState) -> Dict[str, Any]:
    structured_critic = llm.with_structured_output(CriticDecision)
    fin = state.get("financials", {})
    impure = state.get("impermissible_rev_pct", 0.0)
    prompt = f"""
    Finalize Shariah audit verdict:
    - Quant Status: {state['screening_status']}
    - Debt: {fin.get('debt_ratio')}% (< {fin.get('threshold')}%)
    - Liquidity: {fin.get('liquidity_ratio')}% (< {fin.get('threshold')}%)
    - Impure Revenue: {impure}% (< 5.0%)
    - Scholar Summary: {state['scholar_insights']}

    Return 'Rejected' if Quant Status is 'Failed' or Impure Revenue >= 5.0%, else 'Approved'.
    """
    decision = structured_critic.invoke(prompt)
    return {
        "screening_status": decision.screening_status,
        "critic_feedback": decision.critic_feedback,
        "messages": [
            f"[{ts()}] CONSENSUS_AGENT: {state['ticker']} status set to {decision.screening_status.upper()}."
        ],
    }

workflow = StateGraph(ScreeningState)
workflow.add_node("ingestion", data_ingestion_node)
workflow.add_node("analyst", shariah_analyst_node)
workflow.add_node("scholar", rag_scholar_node)
workflow.add_node("critic", critic_node)

workflow.add_edge(START, "ingestion")
workflow.add_edge("ingestion", "analyst")
workflow.add_edge("analyst", "scholar")
workflow.add_edge("scholar", "critic")
workflow.add_edge("critic", END)

compiled_graph = workflow.compile()

# ==========================================
# 5. LIVE EXECUTION WITH REAL-TIME LOGS
# ==========================================
if "audit_result" not in st.session_state:
    st.session_state["audit_result"] = None

if run_btn:
    live_box = st.status("Running multi-agent Shariah compliance audit...", expanded=True)
    initial_state: ScreeningState = {
        "messages": [],
        "ticker": target_ticker,
        "denominator_mode": denominator_mode,
        "financials": {},
        "scholar_insights": "",
        "impermissible_rev_pct": 0.0,
        "critic_feedback": "",
        "screening_status": "Pending",
    }
    logs: List[str] = []
    final_state = dict(initial_state)

    for step in compiled_graph.stream(initial_state):
        for node_name, upd in step.items():
            if "messages" in upd:
                for line in upd["messages"]:
                    logs.append(line)
                    live_box.write(line)
            final_state.update(upd)

    final_state["all_logs"] = logs
    st.session_state["audit_result"] = final_state
    live_box.update(label="Audit completed", state="complete", expanded=False)

res = st.session_state["audit_result"]
if not res:
    st.info("Configure your parameters in the sidebar and click **Run Full Shariah Screening**.")
    st.stop()

fin = res.get("financials", {})
status = res.get("screening_status", "Pending")
is_compliant = status == "Approved"
impure_pct = res.get("impermissible_rev_pct", 0.0)
impure_pass = impure_pct < 5.0

tab1, tab2 = st.tabs([
    "📊 Executive Compliance Summary (View 1)",
    "🔍 Detailed Audit & Trace Dashboard (View 2)",
])

# ==========================================
# VIEW 1: EXECUTIVE SUMMARY (NO COPYRIGHT)
# ==========================================
with tab1:
    banner_cls = "status-banner-pass" if is_compliant else "status-banner-fail"
    banner_label = "COMPLIANT" if is_compliant else "NON-COMPLIANT"
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <div class="status-banner-title">Status: {banner_label}</div>
            <div class="status-banner-title">Ticker: {res.get('ticker')}</div>
            <div class="status-banner-sub">Security: {fin.get('company_name', res.get('ticker'))} &nbsp;|&nbsp; Period: {filing_period}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    thresh = fin.get("threshold", 33.3)
    denom_txt = fin.get("denom_label", "Total Assets")

    with c1:
        b = "badge-pass" if fin.get("debt_pass", True) else "badge-fail"
        lbl = "PASS" if fin.get("debt_pass", True) else "FAIL"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span>Debt Screen</span><span class="{b}">{lbl}</span></div>
                <div class="kpi-value">{fin.get('debt_ratio', 0):.1f}%</div>
                <div class="kpi-sub">Conventional Debt / {denom_txt} &lt; {thresh:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        b = "badge-pass" if fin.get("liq_pass", True) else "badge-fail"
        lbl = "PASS" if fin.get("liq_pass", True) else "FAIL"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span>Liquidity Screen</span><span class="{b}">{lbl}</span></div>
                <div class="kpi-value">{fin.get('liquidity_ratio', 0):.1f}%</div>
                <div class="kpi-sub">Cash + Interest Securities / {denom_txt} &lt; {thresh:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        b = "badge-pass" if impure_pass else "badge-fail"
        lbl = "PASS" if impure_pass else "FAIL"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span>Impermissible Revenue</span><span class="{b}">{lbl}</span></div>
                <div class="kpi-value">{impure_pct:.1f}%</div>
                <div class="kpi-sub">Revenue from Non-Permissible Business &lt; 5.0%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Detailed Audit Log")
    audit_rows = pd.DataFrame([
        {
            "Key Figure": "Conventional Debt",
            "Value": f"{fin.get('debt_ratio', 0):.2f}%",
            "Audit Note": f"Conventional Debt / {denom_txt} < {thresh:.1f}%",
        },
        {
            "Key Figure": "Interest Income Ratio",
            "Value": f"{fin.get('interest_rev_ratio', 0):.2f}%",
            "Audit Note": "Interest Income / Total Revenue < 5.0%",
        },
        {
            "Key Figure": "Non-compliant Business Income",
            "Value": f"{impure_pct:.2f}%",
            "Audit Note": "Total Non-permissible Revenue < 5.0% (AAOIFI Standard No. 21)",
        },
    ])
    st.dataframe(audit_rows, use_container_width=True, hide_index=True)

    st.subheader("Audit Trail Chart")
    hist = fin.get("history", [])
    if hist:
        st.line_chart(pd.DataFrame(hist).set_index("Period"))
    else:
        st.info("Historical balance sheet time series unavailable for this ticker.")

# ==========================================
# VIEW 2: THREE-PANEL AUDIT DASHBOARD
# ==========================================
with tab2:
    st.markdown("## 🕌 Islamic Finance Compliance Audit Dashboard")
    audit_id = f"#IF-{abs(hash(res.get('ticker', 'AAPL'))) % 90000 + 10000}"
    st.markdown(
        f'<span class="meta-pill">👤 Auditor: {auditor_name}</span>'
        f'<span class="meta-pill">🆔 Audit ID: {audit_id}</span>',
        unsafe_allow_html=True,
    )

    col_left, col_mid, col_right = st.columns([1.15, 1.15, 1.2])

    with col_left:
        st.subheader("Financial Ratio Tables")
        with st.container(border=True):
            st.markdown(f"**Quantitative Ratio Assessment ({fin.get('denom_label', 'BVTA')})**")
            st.caption(f"Balance Sheet Ratios (Threshold: {fin.get('threshold', 30.0):.0f}%)")
            bs_table = pd.DataFrame([
                {
                    "Ratio": "Conventional Debt",
                    "Current Value": f"{fin.get('debt_ratio', 0):.2f}%",
                    "Threshold": f"{fin.get('threshold', 30.0):.0f}%",
                    "Status": "✅ PASS" if fin.get("debt_pass", True) else "❌ FAIL",
                },
                {
                    "Ratio": "Accounts Receivable",
                    "Current Value": f"{fin.get('receivables_ratio', 0):.2f}%",
                    "Threshold": f"{fin.get('threshold', 30.0):.0f}%",
                    "Status": "✅ PASS" if fin.get("receivables_ratio", 0) < fin.get("threshold", 30.0) else "❌ FAIL",
                },
                {
                    "Ratio": "Cash & Interest Securities",
                    "Current Value": f"{fin.get('liquidity_ratio', 0):.2f}%",
                    "Threshold": f"{fin.get('threshold', 30.0):.0f}%",
                    "Status": "✅ PASS" if fin.get("liq_pass", True) else "❌ FAIL",
                },
            ])
            st.dataframe(bs_table, use_container_width=True, hide_index=True)

            st.caption("Income Statement Ratios (Threshold: 5%)")
            inc_table = pd.DataFrame([
                {
                    "Ratio": "Non-compliant Revenue Source",
                    "Current Value": f"{impure_pct:.2f}%",
                    "Threshold": "5%",
                    "Status": "✅ PASS" if impure_pct < 5.0 else "❌ FAIL",
                },
                {
                    "Ratio": "Incidental Interest Income",
                    "Current Value": f"{fin.get('interest_rev_ratio', 0):.2f}%",
                    "Threshold": "5%",
                    "Status": "✅ PASS" if fin.get("interest_rev_ratio", 0) < 5.0 else "❌ FAIL",
                },
            ])
            st.dataframe(inc_table, use_container_width=True, hide_index=True)

    with col_mid:
        st.subheader("Portfolio Segment Breakdown")
        with st.container(border=True):
            st.markdown("**Sector & Revenue Source Details**")
            compliant_pct = max(0.0, round(100.0 - impure_pct, 2))
            seg_df = pd.DataFrame([
                {
                    "Ticker": res.get("ticker"),
                    "Company Name": fin.get("company_name", res.get("ticker")),
                    "Primary Sector": fin.get("sector", "N/A"),
                    "Compliant (%)": compliant_pct,
                    "Non-compliant (%)": impure_pct,
                    "Status": "PASS" if is_compliant else "FAIL",
                }
            ])
            st.dataframe(
                seg_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Compliant (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    "Non-compliant (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            st.markdown("**Scholar & Critic Audit Rationale:**")
            st.info(res.get("critic_feedback", ""))
            st.caption(res.get("scholar_insights", ""))

    with col_right:
        st.subheader("Multi-Agent Audit Execution Trace Logs")
        with st.container(border=True):
            st.success("AGENTIC PIPELINE STATUS: COMPLETED")
            trace_text = "\n\n".join(res.get("all_logs", []))
            st.markdown(f'<div class="trace-box">{trace_text}</div>', unsafe_allow_html=True)