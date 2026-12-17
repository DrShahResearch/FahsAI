# 🕋 Agentic AI Shariah Investment Screener

An automated multi-agent compliance auditing application powered by **LangGraph**, **Google Gemini (`gemini-2.5-flash`)**, **Yahoo Finance (`yfinance`)**, and **Streamlit**. The system evaluates publicly traded stocks against AAOIFI (Accounting and Auditing Organization for Islamic Financial Institutions) Shariah screening benchmarks using both quantitative financial ratios and qualitative jurisprudence analysis.

---

## 1. Compilation & System Requirements

Because this application is written in Python, it does not require ahead-of-time compilation (such as C/C++ binaries), though several underlying dependencies (e.g., `pydantic-core`, `numpy`, `pandas`) utilize pre-compiled Rust/C extensions distributed via Python wheels.

* **Python Runtime:** Python `3.10`, `3.11`, or `3.12` (64-bit recommended).
* **Package Manager:** `pip` (`23.0+`) or `uv`.
* **Build Tools (Only if installing from source on non-standard architectures):**
  * **Windows:** Microsoft C++ Build Tools (usually unnecessary when standard binary wheels are downloaded via `pip`).
  * **Linux/macOS:** `gcc` / `clang` and Python development headers (`python3-dev`).
* **Network Access:** Active internet connection required for:
  * Querying live financial fundamentals from Yahoo Finance (`yfinance`).
  * Calling the Google Gemini API (`generativelanguage.googleapis.com`).

---

## 2. Supported Operating Environments

* **Operating Systems:**
  * Windows 10 / Windows 11 (x64 / ARM64)
  * macOS 12+ (Apple Silicon & Intel)
  * Linux (Ubuntu 20.04+, Debian, Fedora, etc.)
* **Hardware Minimums:**
  * **CPU:** 2 cores
  * **RAM:** 2 GB minimum (4 GB recommended)
  * **Disk Space:** ~500 MB for Python virtual environment and dependencies
* **Browser:** Modern web browser (Chrome, Edge, Firefox, Safari) to view the local Streamlit interface.

---

## 3. Dependencies (`requirements.txt`)

| Package | Version | Purpose |
| :--- | :--- | :--- |
| `streamlit` | `>=1.35.0` | Interactive web frontend, sidebar controls, and live agent streaming UI |
| `yfinance` | `>=0.2.40` | Market data ingestion (Market Cap, Total Debt, Cash, Sector, Business Summary) |
| `pydantic` | `>=2.7.0` | Strict schema validation for Gemini structured JSON outputs |
| `langchain-core` | `>=0.2.0` | Base message abstractions (`HumanMessage`, `AIMessage`) |
| `langchain-google-genai` | `>=1.0.5` | Integration with Google's `gemini-2.5-flash` model |
| `langgraph` | `>=0.1.0` | Stateful multi-agent cyclic graph orchestration (`StateGraph`) |

---

## 4. Installation & Setup Guide

### Step 1: Verify Python & `pip`
Open your terminal (PowerShell on Windows) and verify Python is installed and accessible:
```powershell
python --version
python -m pip --version
```
*(If Python is not recognized on Windows, install Python 3.11+ from [python.org](https://www.python.org/downloads/) and ensure **"Add python.exe to PATH"** is checked during installation.)*

### Step 2: Create & Activate a Virtual Environment
Navigate to the project directory and create an isolated environment:

**Windows (PowerShell):**
```powershell
cd "c:\Users\Mohanad\Desktop\Agent Comparison"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or run `.venv\Scripts\python.exe` directly.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Obtain a Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/).
2. Generate a free or paid Gemini API key.

---

## 5. Running the Application

Launch the Streamlit server using Python's module flag:
```powershell
python -m streamlit run app.py
```

1. Open the local URL printed in the terminal (typically `http://localhost:8501`).
2. Paste your **Gemini API Key** into the sidebar input field.
3. Enter a valid stock ticker (e.g., `AAPL`, `TSLA`, `MSFT`, `NKE`) and click **Run Multi-Agent Compliance Audit**.

---

## 6. Multi-Agent Architecture Overview

The pipeline is orchestrated as a cyclic `StateGraph` in LangGraph:

1. **Supervisor Node (`supervisor`):** Acts as the central router using Gemini structured outputs (`RouteDecision`) to inspect `ScreeningState` and decide the next step.
2. **Data Ingestion Agent (`ingestion`):** Queries `yfinance` for balance sheet figures (`marketCap`, `totalDebt`, `totalCash`) and the company's operational description.
3. **Shariah Analyst Agent (`analyst`):** Performs quantitative screening:
   * $\text{Debt Ratio} = \frac{\text{Total Debt}}{\text{Market Cap}} < 33\%$
   * $\text{Cash Ratio} = \frac{\text{Total Cash}}{\text{Market Cap}} < 33\%$
4. **RAG Scholar Agent (`scholar`):** Evaluates the company's `longBusinessSummary` against AAOIFI qualitative rules, distinguishing between prohibited core businesses and permissible core businesses with minor incidental non-compliant revenue streams (< 5% threshold).
5. **Reflector / Critic Agent (`critic`):** Audits both quantitative and qualitative outputs to issue a final structured verdict (`Approved`, `Rejected`, or `Revision`) along with dividend purification guidance where applicable.

---

## 7. Known Code Notes (`app.py`)
* **Duplicate Streamlit Page Config:** `st.set_page_config(...)` currently appears twice in `app.py` (at line 13 and line 222). In newer versions of Streamlit, calling `st.set_page_config()` more than once raises a `StreamlitSetPageConfigMustBeFirstCommandError`. Removing the second UI header block in Section 4 will prevent runtime errors.