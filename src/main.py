import streamlit as st
import os
import time
from threading import Event, Lock, Thread
from dotenv import load_dotenv
from pypdf.errors import PyPdfError
from agents import APITokenLimitError, run_research_team
from database import Database
from documentation import show_documentation
from utils import format_to_plaintext
from pdf_utils import extract_pdf_text
from styles import PAGE_CONFIG, apply_custom_styling, create_footer
from research_service import get_or_run_research, is_error_report


def _update_research_job(job, **updates):
    with job["lock"]:
        job.update(updates)


def _run_research_job(job, topic, api_key, database):
    cancel_event = job["cancel_event"]

    def update_progress(state):
        if cancel_event.is_set():
            return

        current_agent = state.get("current_agent", "")
        progress_by_agent = {
            "researcher": (1 / 3, "Research stage complete. Analyzing findings..."),
            "analyst": (2 / 3, "Analysis complete. Writing the report..."),
            "writer": (0.95, "Report written. Finalizing..."),
        }
        stage_progress = progress_by_agent.get(current_agent)
        if stage_progress:
            progress, message = stage_progress
            _update_research_job(job, progress=progress, status_message=message)

    def run_workflow():
        if not api_key:
            raise ValueError("Please enter your Google API key in the sidebar first.")

        os.environ["GOOGLE_API_KEY"] = api_key
        _update_research_job(
            job,
            progress=0.05,
            status_message="Searching the web and gathering research...",
        )
        return run_research_team(
            topic,
            callback=update_progress,
            cancel_event=cancel_event,
        )

    try:
        result = get_or_run_research(topic, database, run_workflow)
        if result is not None:
            _update_research_job(
                job,
                result=result,
                progress=1.0,
                status_message="Research complete.",
            )
        elif cancel_event.is_set():
            _update_research_job(job, cancelled=True, status_message="Search stopped.")
        else:
            _update_research_job(
                job,
                error="Research workflow ended without producing a report.",
            )
    except APITokenLimitError:
        _update_research_job(job, quota_exhausted=True)
    except Exception as error:
        error_message = str(error).replace(api_key or "", "[redacted]") if api_key else str(error)
        _update_research_job(job, error=error_message)


# Load local configuration, including GOOGLE_API_KEY from the project-root .env file.
load_dotenv()

# Initialize database
db = Database()

# Configure page
st.set_page_config(**PAGE_CONFIG)
apply_custom_styling()

# Create tabs for navigation
tab1, tab2 = st.tabs(["🔍 Research", "📚 Documentation"])

with tab1:
    # Sidebar for API key and history
    with st.sidebar:
        st.subheader("API Configuration")
        api_key = st.text_input("Enter Google API Key", type="password")
        
        st.markdown("---")
        st.header("Previous Reports")
        recent_research = db.get_recent_research()
        
        if recent_research:
            for i, entry in enumerate(recent_research):
                if st.button(f"📄 {entry['topic']}", key=f"history_{i}"):
                    if "current_report" in st.session_state:
                        del st.session_state["current_report"]
                    st.session_state["selected_report"] = entry
                    st.rerun()

    # Main research interface
    st.title("🤖 SearchPro Research Agent")
    st.write("Enter a research topic and let the AI research team generate a detailed report for you.")

    uploaded_pdf = st.file_uploader("Upload a PDF to extract its text", type=["pdf"])
    if uploaded_pdf is not None:
        try:
            extracted_pdf_text = extract_pdf_text(uploaded_pdf.getvalue())
        except PyPdfError as error:
            st.error(f"Could not extract text from the uploaded PDF: {error}")
        else:
            if extracted_pdf_text:
                st.text_area("Extracted PDF text", extracted_pdf_text, height=300)
                st.download_button(
                    "Download extracted text",
                    data=extracted_pdf_text,
                    file_name=f"{os.path.splitext(uploaded_pdf.name)[0]}.txt",
                    mime="text/plain",
                )
            else:
                st.warning("No extractable text was found in this PDF. Scanned pages may require OCR.")

    topic = st.text_input("Enter research topic", "")
    active_job = st.session_state.get("research_job")
    search_running = bool(
        active_job and active_job["thread"].is_alive()
    )
    col1, col2 = st.columns(2)
    
    with col1:
        research_button = st.button("Run Research", disabled=search_running)
    with col2:
        clear_button = st.button("🗑️ Clear Previous Output")

    # Handle button actions and display reports
    if clear_button:
        if "current_report" in st.session_state:
            del st.session_state["current_report"]
        if "selected_report" in st.session_state:
            del st.session_state["selected_report"]
        st.rerun()

    if research_button and topic.strip():
        job = {
            "cancel_event": Event(),
            "lock": Lock(),
            "progress": 0.0,
            "status_message": "Starting research...",
        }
        job["thread"] = Thread(
            target=_run_research_job,
            args=(job, topic, api_key, db),
            daemon=True,
        )
        st.session_state["research_job"] = job
        job["thread"].start()

    job = st.session_state.get("research_job")
    if job:
        thread = job["thread"]
        if thread.is_alive():
            st.subheader("Research progress")
            st.caption("Progress reflects completed pipeline stages; an active API request may take time.")
            progress_bar = st.progress(0.0)
            status_message = st.empty()
            stop_clicked = st.button(
                "Stop Search",
                key="stop_research",
                disabled=job["cancel_event"].is_set(),
            )
            if stop_clicked:
                job["cancel_event"].set()
                _update_research_job(
                    job,
                    status_message="Stop requested. Waiting for the current API request to finish...",
                )

            while thread.is_alive():
                with job["lock"]:
                    progress = job["progress"]
                    message = job["status_message"]
                progress_bar.progress(progress)
                status_message.info(message)
                time.sleep(0.25)
            thread.join()

        if not job.get("displayed"):
            with job["lock"]:
                result = job.get("result")
                error = job.get("error")
                quota_exhausted = job.get("quota_exhausted", False)
                cancelled = job.get("cancelled", False)
            if result is not None:
                st.session_state["current_report"] = result
                if result["cached"]:
                    st.success("⚡ Loaded cached report without calling Gemini.")
                else:
                    st.success("✨ Research completed successfully!")
            elif quota_exhausted:
                st.error(
                    "The Gemini API quota or token limit has been reached. "
                    "The search was stopped to avoid further API calls. "
                    "Check your Google AI Studio quota and billing, then try again later."
                )
            elif cancelled:
                st.warning("Search stopped. No further research stages were started.")
            elif error:
                st.error(f"An error occurred: {error}")
            job["displayed"] = True

    # Display reports
    report_container = st.container()
    with report_container:
        discarded_failed_report = False
        for report_key in ("current_report", "selected_report"):
            report_entry = st.session_state.get(report_key)
            if report_entry and is_error_report(report_entry.get("report", "")):
                del st.session_state[report_key]
                discarded_failed_report = True
        if discarded_failed_report:
            st.warning("A previous failed report was discarded. Run the search again for a fresh report.")

        if "current_report" in st.session_state:
            entry = st.session_state["current_report"]
            st.subheader("Current Research Report")
            st.markdown(f"**Topic:** {entry['topic']}")
            st.markdown(entry['report'])
            
            # Download buttons
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download as Markdown",
                    data=entry["report"],
                    file_name=f"{entry['topic'].replace(' ', '_')}_report.md",
                    mime="text/markdown"
                )
            with col2:
                plain_text = format_to_plaintext(entry["report"])
                st.download_button(
                    label="Download as Plain Text",
                    data=plain_text,
                    file_name=f"{entry['topic'].replace(' ', '_')}_report.txt",
                    mime="text/plain"
                )
        
        # Show selected report from history if available
        elif "selected_report" in st.session_state:
            entry = st.session_state["selected_report"]
            st.subheader("Selected Report from History")
            st.markdown(f"**Topic:** {entry['topic']}")
            st.markdown(f"**Date:** {entry['date']}")
            st.markdown(entry['report'])
            
            # Download buttons
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download MD",
                    data=entry["report"],
                    file_name=f"{entry['topic'].replace(' ', '_')}_report.md",
                    mime="text/markdown",
                    key=f"selected_md"
                )
            with col2:
                plain_text = format_to_plaintext(entry["report"])
                st.download_button(
                    label="Download TXT",
                    data=plain_text,
                    file_name=f"{entry['topic'].replace(' ', '_')}_report.txt",
                    mime="text/plain",
                    key=f"selected_txt"
                )

with tab2:
    show_documentation()

create_footer()