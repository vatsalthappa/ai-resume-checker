"""AI Resume Screening Agent - Streamlit dashboard.

Upload one job description and multiple resumes (PDF/DOCX/TXT), score
every candidate with semantic similarity + rule-based matching, rank
them, generate AI explanations via Groq, and export CSV/JSON.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import get_settings, setup_logging
from utils.constants import (
    WEIGHT_CERTIFICATIONS,
    WEIGHT_EDUCATION,
    WEIGHT_EXPERIENCE,
    WEIGHT_SEMANTIC,
    WEIGHT_SKILLS,
)
from utils.exporter import (
    results_to_csv,
    results_to_dataframe,
    results_to_json,
    save_results,
)
from utils.extractor import build_candidate_profile, build_job_requirements
from utils.groq_client import GroqExplainer
from utils.models import ScreeningResult
from utils.parser import ParserError, extract_text
from utils.ranker import filter_results, rank_candidates, sort_results
from utils.scorer import score_candidate, semantic_similarity_scores
from utils.validator import (
    validate_extracted_text,
    validate_file,
    validate_job_description,
)

setup_logging()
logger = logging.getLogger("app")
settings = get_settings()

# ---------------------------------------------------------------------------
# Page config & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screening Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
    .stApp { background-color: #0e1117; }
    .main-title {
        font-size: 2.1rem; font-weight: 700;
        background: linear-gradient(90deg, #4f8bf9, #a56bff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle { color: #9aa4b2; font-size: 1.0rem; margin-top: 0.2rem; }
    .candidate-card {
        background: #161b26; border: 1px solid #2a3140;
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.8rem;
    }
    .candidate-card h4 { margin: 0 0 0.3rem 0; color: #e6e9ef; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.75rem; font-weight: 600; margin-right: 6px;
        background: #223; color: #8ab4ff; border: 1px solid #33415c;
    }
    .badge-missing { background: #2a1a1a; color: #ff9b9b; border-color: #5c3333; }
    .score-pill {
        font-size: 1.3rem; font-weight: 700; color: #4f8bf9;
    }
    div[data-testid="stMetric"] {
        background: #161b26; border: 1px solid #2a3140;
        border-radius: 10px; padding: 0.6rem 0.8rem;
    }
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def _init_state() -> None:
    """Initialise all session-state keys used by the app."""
    defaults = {
        "results": None,          # list[ScreeningResult]
        "job": None,              # JobRequirements
        "skipped_files": [],      # list[str]
        "analysis_done": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_init_state()


# ---------------------------------------------------------------------------
# Cached heavy resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def _load_embedding_model():
    """Warm the sentence-transformer model once per server process."""
    from utils.scorer import get_embedding_model

    return get_embedding_model()


@st.cache_resource
def _get_explainer() -> GroqExplainer:
    """Create the Groq explainer once per server process."""
    return GroqExplainer(api_key=settings.groq_api_key, model=settings.groq_model)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_analysis(jd_file, resume_files, use_llm: bool) -> None:
    """Execute the full screening pipeline and store results in state."""
    progress = st.progress(0, text="Reading job description...")
    skipped: list[str] = []

    # 1. Job description ----------------------------------------------------
    try:
        jd_text = extract_text(jd_file.name, jd_file.getvalue())
    except ParserError as exc:
        st.error(f"Job description could not be read: {exc}")
        progress.empty()
        return
    jd_check = validate_job_description(jd_text)
    if not jd_check.is_valid:
        st.error(jd_check.message)
        progress.empty()
        return
    job = build_job_requirements(jd_text)

    # 2. Parse resumes -------------------------------------------------------
    profiles = []
    total = len(resume_files)
    for index, upload in enumerate(resume_files, start=1):
        progress.progress(
            0.05 + 0.45 * index / total,
            text=f"Parsing resume {index}/{total}: {upload.name}",
        )
        file_check = validate_file(upload.name, upload.size)
        if not file_check.is_valid:
            skipped.append(file_check.message)
            continue
        try:
            raw_text = extract_text(upload.name, upload.getvalue())
        except ParserError as exc:
            skipped.append(str(exc))
            continue
        text_check = validate_extracted_text(upload.name, raw_text)
        if not text_check.is_valid:
            skipped.append(text_check.message)
            continue
        profiles.append(build_candidate_profile(upload.name, raw_text))

    if not profiles:
        st.error("No resumes could be processed. Check the skipped-file details.")
        st.session_state.skipped_files = skipped
        progress.empty()
        return

    # 3. Semantic similarity (batch) -----------------------------------------
    progress.progress(0.55, text="Computing semantic similarity (MiniLM)...")
    _load_embedding_model()
    sem_scores = semantic_similarity_scores(
        job.clean_text, [p.clean_text for p in profiles]
    )

    # 4. Component scores + ranking ------------------------------------------
    progress.progress(0.7, text="Scoring and ranking candidates...")
    results = [
        ScreeningResult(profile=p, scores=score_candidate(p, job, s))
        for p, s in zip(profiles, sem_scores)
    ]
    results = rank_candidates(results)

    # 5. AI explanations -------------------------------------------------------
    explainer = _get_explainer()
    for index, result in enumerate(results, start=1):
        progress.progress(
            0.7 + 0.3 * index / len(results),
            text=f"Generating explanation {index}/{len(results)}...",
        )
        result.explanation = (
            explainer.explain(result, job)
            if use_llm
            else explainer._fallback_explanation(result, job)
        )

    # 6. Persist to output/ -----------------------------------------------------
    try:
        save_results(results, settings.output_dir, job.clean_text)
    except OSError:
        logger.exception("Could not write results to output directory")

    progress.progress(1.0, text="Done!")
    progress.empty()
    st.session_state.results = results
    st.session_state.job = job
    st.session_state.skipped_files = skipped
    st.session_state.analysis_done = True


# ---------------------------------------------------------------------------
# UI building blocks
# ---------------------------------------------------------------------------
def render_sidebar():
    """Sidebar: logo, uploads, options, filters. Returns UI selections."""
    with st.sidebar:
        st.markdown("## 🤖 TalentScan AI")
        st.caption("Your Company Logo Here")
        st.divider()

        st.markdown("### 📄 1. Job Description")
        jd_file = st.file_uploader(
            "Upload JD (PDF / DOCX / TXT)",
            type=["pdf", "docx", "txt"],
            key="jd_upload",
        )

        st.markdown("### 📚 2. Resumes")
        resume_files = st.file_uploader(
            "Upload resumes (20+ supported)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="resume_upload",
        )
        if resume_files:
            st.caption(f"{len(resume_files)} file(s) selected")

        st.markdown("### ⚙️ 3. Options")
        use_llm = st.toggle(
            "AI explanations (Groq)",
            value=settings.has_groq_key,
            disabled=not settings.has_groq_key,
            help="Set GROQ_API_KEY in .env to enable. Falls back to "
                 "rule-based explanations when disabled.",
        )
        if not settings.has_groq_key:
            st.info("No GROQ_API_KEY found - rule-based explanations will be used.")

        analyze = st.button(
            "🚀 Analyze Candidates",
            type="primary",
            use_container_width=True,
            disabled=not (jd_file and resume_files),
        )

        st.divider()
        st.markdown("### 🔎 Filters")
        search = st.text_input("Search name / email / file")
        min_score = st.slider("Min final score", 0, 100, 0)
        min_exp = st.slider("Min experience (years)", 0, 20, 0)
        skill_filter = st.text_input("Must-have skill", placeholder="e.g. python")
        sort_by = st.selectbox(
            "Sort by",
            ["Final Score", "Semantic Similarity", "Skill Match",
             "Experience (Years)", "Name"],
        )
        ascending = st.checkbox("Ascending order", value=False)

    return jd_file, resume_files, use_llm, analyze, {
        "search": search,
        "min_score": float(min_score),
        "min_experience": float(min_exp),
        "required_skill": skill_filter,
        "sort_by": sort_by,
        "ascending": ascending,
    }


def render_metrics(results: list[ScreeningResult]) -> None:
    """Top-line metric cards."""
    scores = [r.scores.final_score for r in results]
    strong = sum(1 for s in scores if s >= 70)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Candidates", len(results))
    col2.metric("Top Score", f"{max(scores):.1f}")
    col3.metric("Average Score", f"{sum(scores) / len(scores):.1f}")
    col4.metric("Strong Fits (≥70)", strong)
    col5.metric(
        "Avg Skill Match",
        f"{sum(r.scores.skill_match for r in results) / len(results):.0f}%",
    )


def render_top_candidate(results: list[ScreeningResult]) -> None:
    """Highlight the #1 ranked candidate."""
    top = min(results, key=lambda r: r.rank)
    st.markdown("### 🏆 Top Candidate")
    with st.container(border=True):
        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"#### {top.profile.name}")
            contact = " · ".join(
                x for x in (top.profile.email, top.profile.phone) if x
            )
            if contact:
                st.caption(contact)
            st.write(top.explanation)
        with right:
            st.metric("Final Score", f"{top.scores.final_score:.1f}/100")
            st.metric("Skill Match", f"{top.scores.skill_match:.0f}%")


def render_charts(results: list[ScreeningResult]) -> None:
    """Bar chart of top candidates + pie chart of fit distribution."""
    col1, col2 = st.columns([3, 2])
    top10 = sorted(results, key=lambda r: r.rank)[:10]

    with col1:
        st.markdown("#### Top Candidates by Final Score")
        bar_df = pd.DataFrame({
            "Candidate": [r.profile.name for r in top10],
            "Final Score": [r.scores.final_score for r in top10],
        })
        fig = px.bar(
            bar_df, x="Final Score", y="Candidate", orientation="h",
            color="Final Score", color_continuous_scale="Blues",
            range_x=[0, 100],
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", height=380, margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Fit Distribution")
        buckets = {"Strong (≥70)": 0, "Moderate (50-69)": 0, "Weak (<50)": 0}
        for r in results:
            s = r.scores.final_score
            if s >= 70:
                buckets["Strong (≥70)"] += 1
            elif s >= 50:
                buckets["Moderate (50-69)"] += 1
            else:
                buckets["Weak (<50)"] += 1
        pie = go.Figure(
            go.Pie(
                labels=list(buckets.keys()),
                values=list(buckets.values()),
                hole=0.45,
                marker=dict(colors=["#4f8bf9", "#f2b84b", "#e5534b"]),
            )
        )
        pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#c9d1d9",
            height=380, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(pie, use_container_width=True)


def render_score_composition() -> None:
    """Explain the scoring formula with a small horizontal bar."""
    with st.expander("ℹ️ How the final score is calculated"):
        weights = {
            "Semantic Similarity": WEIGHT_SEMANTIC,
            "Skill Match": WEIGHT_SKILLS,
            "Experience": WEIGHT_EXPERIENCE,
            "Education": WEIGHT_EDUCATION,
            "Certifications": WEIGHT_CERTIFICATIONS,
        }
        wdf = pd.DataFrame({
            "Component": list(weights.keys()),
            "Weight (%)": [w * 100 for w in weights.values()],
        })
        st.dataframe(wdf, hide_index=True, use_container_width=True)
        st.caption(
            "Final Score = 50% Semantic Similarity + 20% Skill Match + "
            "15% Experience + 10% Education + 5% Certifications"
        )


def render_table(results: list[ScreeningResult]) -> None:
    """Full ranking table."""
    st.markdown("#### 📋 Ranking Table")
    df = results_to_dataframe(results)
    display_cols = [
        "rank", "candidate_name", "final_score", "semantic_similarity",
        "skill_match", "experience_match", "education_match",
        "certification_match", "experience_years", "email", "phone",
    ]
    st.dataframe(
        df[display_cols],
        hide_index=True,
        use_container_width=True,
        column_config={
            "final_score": st.column_config.ProgressColumn(
                "Final Score", min_value=0, max_value=100, format="%.1f"
            ),
        },
    )


def render_candidate_cards(results: list[ScreeningResult]) -> None:
    """Expandable per-candidate detail cards."""
    st.markdown("#### 👤 Candidate Details")
    for result in results:
        profile, scores = result.profile, result.scores
        title = (
            f"#{result.rank}  {profile.name} — {scores.final_score:.1f}/100 "
            f"({profile.file_name})"
        )
        with st.expander(title):
            info_col, score_col = st.columns([3, 2])
            with info_col:
                st.markdown(
                    f"**Email:** {profile.email or '—'}  \n"
                    f"**Phone:** {profile.phone or '—'}  \n"
                    f"**Experience:** {profile.experience_years:g} years"
                )
                if scores.matched_skills:
                    st.markdown(
                        "**Matched skills:** "
                        + " ".join(
                            f"<span class='badge'>{s}</span>"
                            for s in scores.matched_skills
                        ),
                        unsafe_allow_html=True,
                    )
                if scores.missing_skills:
                    st.markdown(
                        "**Missing skills:** "
                        + " ".join(
                            f"<span class='badge badge-missing'>{s}</span>"
                            for s in scores.missing_skills
                        ),
                        unsafe_allow_html=True,
                    )
                if profile.education:
                    st.markdown("**Education:** " + "; ".join(profile.education[:3]))
                if profile.certifications:
                    st.markdown(
                        "**Certifications:** " + "; ".join(profile.certifications[:4])
                    )
                if profile.projects:
                    st.markdown("**Projects:**")
                    for proj in profile.projects[:5]:
                        st.markdown(f"- {proj}")
            with score_col:
                comp_df = pd.DataFrame({
                    "Component": ["Semantic", "Skills", "Experience",
                                  "Education", "Certifications"],
                    "Score": [
                        scores.semantic_similarity, scores.skill_match,
                        scores.experience_match, scores.education_match,
                        scores.certification_match,
                    ],
                })
                radar = px.bar(
                    comp_df, x="Score", y="Component", orientation="h",
                    range_x=[0, 100], color_discrete_sequence=["#4f8bf9"],
                )
                radar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", height=220,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(
                    radar, use_container_width=True,
                    key=f"comp_chart_{result.rank}_{profile.file_name}",
                )
            st.info(f"🧠 **AI Assessment:** {result.explanation}")


def render_downloads(results: list[ScreeningResult], job_text: str) -> None:
    """CSV / JSON download buttons."""
    st.markdown("#### ⬇️ Export Results")
    col1, col2, _ = st.columns([1, 1, 3])
    col1.download_button(
        "Download CSV",
        data=results_to_csv(results),
        file_name="screening_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    col2.download_button(
        "Download JSON",
        data=results_to_json(results, job_text),
        file_name="screening_results.json",
        mime="application/json",
        use_container_width=True,
    )
    st.caption(f"Copies are also saved to `{settings.output_dir}`.")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
def main() -> None:
    """Compose the full dashboard."""
    st.markdown(
        '<p class="main-title">AI Resume Screening Agent</p>'
        '<p class="subtitle">Semantic candidate ranking powered by '
        "Sentence Transformers + Groq LLM</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    jd_file, resume_files, use_llm, analyze, filters = render_sidebar()

    if analyze and jd_file and resume_files:
        with st.spinner("Running screening pipeline..."):
            run_analysis(jd_file, resume_files, use_llm)

    if st.session_state.skipped_files:
        with st.expander(
            f"⚠️ {len(st.session_state.skipped_files)} file(s) skipped"
        ):
            for message in st.session_state.skipped_files:
                st.warning(message)

    results = st.session_state.results
    if not st.session_state.analysis_done or not results:
        st.info(
            "👈 Upload a **job description** and **resumes** in the sidebar, "
            "then click **Analyze Candidates**.\n\n"
            "Sample files are available in the `sample_data/` folder."
        )
        render_score_composition()
        return

    # Apply search / filter / sort from the sidebar.
    visible = filter_results(
        results,
        search=filters["search"],
        min_score=filters["min_score"],
        min_experience=filters["min_experience"],
        required_skill=filters["required_skill"],
    )
    visible = sort_results(visible, filters["sort_by"], filters["ascending"])

    render_metrics(results)
    st.divider()
    render_top_candidate(results)
    st.divider()
    render_charts(results)
    render_score_composition()
    st.divider()

    if not visible:
        st.warning("No candidates match the current filters.")
    else:
        if len(visible) != len(results):
            st.caption(f"Showing {len(visible)} of {len(results)} candidates")
        render_table(visible)
        render_candidate_cards(visible)

    st.divider()
    render_downloads(results, st.session_state.job.clean_text)


if __name__ == "__main__":
    main()
