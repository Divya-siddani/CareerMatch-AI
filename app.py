
import streamlit as st
import sqlite3
import pandas as pd
import re
import html
from datetime import date
from io import BytesIO

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm

import plotly.express as px


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CareerMatch AI",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 CareerMatch AI")
st.caption("AI-Powered Resume Analyzer and Career Recommendation System")


# ==================================================
# 2. DATABASE
# ==================================================

conn = sqlite3.connect(
    "career_match.db",
    check_same_thread=False
)

conn.execute("PRAGMA foreign_keys = ON")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS analysis_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_role TEXT,
    analysis_date TEXT,
    match_score REAL,
    required_skills INTEGER,
    matched_skills INTEGER,
    missing_skills INTEGER
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS analysis_skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    skill TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (analysis_id)
    REFERENCES analysis_history(id)
)
""")

conn.commit()


# ==================================================
# 3. SKILL DATABASE
# ==================================================

skill_recommendations = {
    "python": "Practice Python programming and solve coding problems.",
    "java": "Learn Java OOP concepts and collections.",
    "c++": "Practice C++ STL, OOP and DSA.",
    "sql": "Learn joins, subqueries, indexes and database queries.",
    "machine learning": "Study supervised learning and model evaluation.",
    "deep learning": "Learn neural networks and deep learning frameworks.",
    "html": "Practice semantic HTML and page structure.",
    "css": "Learn Flexbox, Grid and responsive web design.",
    "javascript": "Practice JavaScript ES6 and DOM manipulation.",
    "react": "Learn React components, hooks and state management.",
    "node.js": "Learn REST APIs and backend development.",
    "mongodb": "Practice MongoDB queries and document databases.",
    "mysql": "Learn relational database design and SQL queries.",
    "aws": "Explore EC2, S3 and cloud deployment.",
    "azure": "Learn Azure fundamentals and cloud services.",
    "data analysis": "Practice data cleaning and data visualization.",
    "pandas": "Practice DataFrames and data manipulation.",
    "numpy": "Learn arrays and numerical operations.",
    "scikit-learn": "Practice preprocessing and machine learning models.",
    "git": "Learn commits, branches and version control.",
    "docker": "Learn containers, images and Dockerfiles.",
    "streamlit": "Build interactive Python applications using Streamlit.",
    "flask": "Learn Flask routing and REST API development.",
    "django": "Learn Django models, views and templates.",
    "rest api": "Learn HTTP methods and API development.",
    "data structures": "Practice arrays, linked lists, stacks and queues.",
    "algorithms": "Practice searching, sorting, recursion and dynamic programming.",
    "oops": "Learn encapsulation, inheritance, polymorphism and abstraction.",
    "dbms": "Study normalization, transactions and database design.",
    "operating systems": "Study processes, threads, memory and scheduling.",
    "computer networks": "Learn TCP/IP, HTTP, DNS and networking fundamentals.",
    "pytorch": "Learn tensors, neural networks and model training using PyTorch.",
    "tensorflow": "Practice building and training deep learning models.",
    "linux": "Learn Linux commands, permissions and shell scripting.",
    "excel": "Practice formulas, pivot tables and data analysis.",
    "power bi": "Learn dashboards, DAX and data visualization.",
    "tableau": "Practice interactive dashboards and data visualization.",
    "c": "Practice C programming, pointers and memory management.",
    "api": "Learn API integration, HTTP requests and responses.",
    "problem solving": "Practice coding problems and logical reasoning.",
    "cloud computing": "Learn cloud infrastructure and deployment."
}

ALL_SKILLS = list(skill_recommendations.keys())

skill_aliases = {
    "python": ["python3"],
    "c++": ["cpp", "cplusplus"],
    "javascript": ["js", "ecmascript"],
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "node.js": ["nodejs", "node js"],
    "rest api": ["rest apis", "restful api", "restful apis"],
    "data structures": ["data structure", "dsa"],
    "oops": ["oop", "object oriented programming"],
    "computer networks": ["networking", "computer networking"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "power bi": ["powerbi"],
    "c": ["c language"],
    "api": ["apis", "application programming interface"],
    "cloud computing": ["cloud"]
}


# ==================================================
# 4. JOB ROLE DATABASE
# ==================================================

role_requirements = {
    "Python Developer": [
        "python", "sql", "oops", "data structures",
        "algorithms", "git", "rest api"
    ],

    "Java Developer": [
        "java", "oops", "sql", "data structures",
        "algorithms", "dbms", "git"
    ],

    "C++ Developer": [
        "c++", "oops", "data structures",
        "algorithms", "problem solving", "git"
    ],

    "Frontend Developer": [
        "html", "css", "javascript", "react",
        "git", "api"
    ],

    "Full Stack Developer": [
        "html", "css", "javascript", "react",
        "node.js", "mongodb", "rest api", "git"
    ],

    "Backend Developer": [
        "python", "java", "sql", "rest api",
        "dbms", "git", "docker"
    ],

    "Data Analyst": [
        "python", "sql", "pandas", "numpy",
        "excel", "data analysis", "power bi"
    ],

    "Data Scientist": [
        "python", "sql", "pandas", "numpy",
        "machine learning", "scikit-learn",
        "data analysis"
    ],

    "Machine Learning Engineer": [
        "python", "machine learning", "deep learning",
        "scikit-learn", "pandas", "numpy",
        "tensorflow", "pytorch"
    ],

    "AI Engineer": [
        "python", "machine learning", "deep learning",
        "pytorch", "tensorflow", "numpy",
        "algorithms"
    ],

    "DevOps Engineer": [
        "linux", "docker", "aws", "git",
        "cloud computing", "python"
    ],

    "Cloud Engineer": [
        "aws", "azure", "cloud computing",
        "linux", "docker", "computer networks"
    ],

    "Database Developer": [
        "sql", "mysql", "mongodb", "dbms",
        "python", "data structures"
    ],

    "Business Intelligence Analyst": [
        "sql", "excel", "power bi",
        "tableau", "data analysis", "python"
    ]
}


# ==================================================
# 5. TEXT PROCESSING
# ==================================================

def clean_text(text):

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def contains_term(text, term):

    cleaned = clean_text(text)
    cleaned_term = clean_text(term)

    if not cleaned_term:
        return False

    return f" {cleaned_term} " in f" {cleaned} "


def detect_skills(text):

    found = []

    for skill in ALL_SKILLS:

        names = [skill] + skill_aliases.get(skill, [])

        detected = False

        for name in names:

            if name == "c++":

                if re.search(r"(?<!\w)c\+\+(?!\w)", text.lower()):
                    detected = True
                    break

            elif name == "node.js":

                if re.search(r"(?<!\w)node[\s.]js(?!\w)", text.lower()):
                    detected = True
                    break

            elif contains_term(text, name):

                detected = True
                break

        if detected:
            found.append(skill)

    return found


def extract_pdf_text(uploaded_file):

    uploaded_file.seek(0)

    reader = PdfReader(uploaded_file)

    extracted_text = ""

    for pdf_page in reader.pages:

        page_text = pdf_page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    return extracted_text


# ==================================================
# 6. AI SEMANTIC MODEL
# ==================================================

@st.cache_resource
def load_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


def calculate_similarity(resume_text, job_description):

    model = load_model()

    embeddings = model.encode(
        [resume_text, job_description],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    similarity = float(
        embeddings[0] @ embeddings[1]
    )

    return round(
        max(0, min(100, similarity * 100)),
        2
    )


# ==================================================
# 7. KEYWORD EXTRACTION
# ==================================================

def extract_keywords(job_description):

    sentences = re.split(
        r"[.!?\n]+",
        job_description
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip().split()) >= 2
    ]

    if not sentences:
        sentences = [job_description]

    extra_stopwords = {
        "experience", "required", "requirements",
        "preferred", "responsibilities", "candidate",
        "candidates", "ability", "knowledge",
        "skills", "skill", "role", "work",
        "team", "years", "year", "looking",
        "strong", "good", "excellent",
        "including", "must", "should"
    }

    stopwords = sorted(
        set(ENGLISH_STOP_WORDS).union(extra_stopwords)
    )

    vectorizer = TfidfVectorizer(
        stop_words=stopwords,
        ngram_range=(1, 2),
        max_features=100
    )

    try:

        matrix = vectorizer.fit_transform(sentences)

        words = vectorizer.get_feature_names_out()

        scores = matrix.sum(axis=0).A1

        keyword_scores = list(zip(words, scores))

        keyword_scores.sort(
            key=lambda x: x[1],
            reverse=True
        )

        return [
            word for word, score in keyword_scores[:15]
        ]

    except ValueError:

        return []


def compare_keywords(resume_text, keywords):

    matched = []
    missing = []

    for keyword in keywords:

        if contains_term(resume_text, keyword):
            matched.append(keyword)
        else:
            missing.append(keyword)

    return matched, missing


# ==================================================
# 8. RESUME SECTION CHECK
# ==================================================

def check_resume_sections(resume_text):

    lines = [
        line.strip().lower()
        for line in resume_text.splitlines()
        if line.strip()
    ]

    headings = []

    for line in lines:

        normalized = re.sub(
            r"[^a-z0-9\s]",
            "",
            line
        )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized
        ).strip()

        headings.append(normalized)

    section_patterns = {
        "Education": [
            "education",
            "academic background",
            "educational qualifications"
        ],

        "Skills": [
            "skills",
            "technical skills",
            "core skills",
            "technical expertise"
        ],

        "Projects": [
            "projects",
            "academic projects",
            "personal projects",
            "project experience"
        ],

        "Experience": [
            "experience",
            "work experience",
            "professional experience",
            "internship",
            "internships"
        ],

        "Certifications": [
            "certifications",
            "certificates"
        ],

        "Achievements": [
            "achievements",
            "awards",
            "accomplishments"
        ]
    }

    weights = {
        "Education": 20,
        "Skills": 20,
        "Projects": 20,
        "Experience": 20,
        "Certifications": 10,
        "Achievements": 10
    }

    section_status = {}
    score = 0

    for section, possible_headings in section_patterns.items():

        present = any(
            heading in possible_headings
            for heading in headings
        )

        section_status[section] = present

        if present:
            score += weights[section]

    email_found = bool(
        re.search(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            resume_text
        )
    )

    phone_found = bool(
        re.search(
            r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)",
            resume_text
        )
    )

    linkedin_found = "linkedin.com" in resume_text.lower()

    contact_status = {
        "Email": email_found,
        "Phone": phone_found,
        "LinkedIn": linkedin_found
    }

    return score, section_status, contact_status


# ==================================================
# 9. JOB ROLE RECOMMENDATIONS
# ==================================================

def recommend_job_roles(resume_skills):

    results = []

    resume_skill_set = set(resume_skills)

    for role, required_skills in role_requirements.items():

        matched = [
            skill for skill in required_skills
            if skill in resume_skill_set
        ]

        missing = [
            skill for skill in required_skills
            if skill not in resume_skill_set
        ]

        score = (
            len(matched) / len(required_skills) * 100
        )

        results.append({
            "Role": role,
            "Match Percentage": round(score, 2),
            "Matched Skills": matched,
            "Missing Skills": missing
        })

    results.sort(
        key=lambda x: x["Match Percentage"],
        reverse=True
    )

    return results


# ==================================================
# 10. PERSONALIZED RECOMMENDATIONS
# ==================================================

def generate_recommendations(
    missing_skills,
    missing_keywords,
    section_status,
    contact_status
):

    recommendations = []

    for skill in missing_skills:

        recommendations.append(
            f"{skill.upper()}: "
            + skill_recommendations.get(
                skill,
                f"Improve your knowledge of {skill}."
            )
        )

    if missing_keywords:

        recommendations.append(
            "Review missing job description keywords and include "
            "relevant ones where they accurately describe your experience."
        )

    for section, present in section_status.items():

        if not present:

            recommendations.append(
                f"Consider adding a clearly titled {section} section."
            )

    for item, present in contact_status.items():

        if not present:

            recommendations.append(
                f"Consider adding your {item} information."
            )

    if not recommendations:

        recommendations.append(
            "Your resume covers the detected requirements. "
            "Continue improving your project descriptions and achievements."
        )

    return recommendations


# ==================================================
# 11. RESUME BULLET POINT IMPROVER
# ==================================================

def extract_bullet_points(resume_text):

    bullets = []

    for line in resume_text.splitlines():

        line = line.strip()

        line = re.sub(
            r"^[•●▪◦\-*]+\s*",
            "",
            line
        )

        line = line.strip()

        words = line.split()

        if 5 <= len(words) <= 45:

            if not line.endswith(":"):

                bullets.append(line)

    return list(dict.fromkeys(bullets))


def improve_bullet_point(original):

    text = original.strip()

    text = re.sub(
        r"^[•●▪◦\-*]+\s*",
        "",
        text
    )

    text = re.sub(
        r"^(i|we)\s+",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    replacements = [
        (
            r"^responsible for\s+",
            "Managed "
        ),
        (
            r"^worked on\s+",
            "Contributed to "
        ),
        (
            r"^helped with\s+",
            "Supported "
        ),
        (
            r"^helped\s+",
            "Assisted with "
        ),
        (
            r"^made\s+",
            "Developed "
        ),
        (
            r"^created\s+",
            "Designed and developed "
        ),
        (
            r"^used\s+",
            "Applied "
        ),
        (
            r"^did\s+",
            "Executed "
        ),
        (
            r"^handled\s+",
            "Managed "
        ),
        (
            r"^learned\s+",
            "Applied knowledge of "
        ),
        (
            r"^involved in\s+",
            "Contributed to "
        ),
        (
            r"^participated in\s+",
            "Collaborated on "
        ),
        (
            r"^worked with\s+",
            "Collaborated with "
        )
    ]

    improved = text

    for pattern, replacement in replacements:

        if re.search(
            pattern,
            improved,
            flags=re.IGNORECASE
        ):

            improved = re.sub(
                pattern,
                replacement,
                improved,
                count=1,
                flags=re.IGNORECASE
            )

            break

    improved = improved.strip()

    if improved:

        improved = improved[0].upper() + improved[1:]

    if improved and improved[-1] not in ".!?":
        improved += "."

    return improved


def get_bullet_keywords(bullet, job_description):

    if not job_description.strip():
        return [], []

    keywords = extract_keywords(job_description)

    matched = []
    missing = []

    for keyword in keywords:

        if contains_term(bullet, keyword):
            matched.append(keyword)
        else:
            missing.append(keyword)

    return matched, missing


# ==================================================
# 12. PDF REPORT
# ==================================================

def generate_pdf_report(
    job_role,
    match_score,
    matched_skills,
    missing_skills,
    matched_keywords,
    missing_keywords,
    quality_score,
    section_status,
    contact_status,
    recommendations
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "CareerMatch AI - Analysis Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            f"<b>Job Role:</b> {html.escape(job_role)}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"<b>Analysis Date:</b> {date.today()}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            f"Semantic Match Score: {match_score}%",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            "This is a semantic similarity score, not a hiring probability "
            "or a certified ATS score.",
            styles["Normal"]
        )
    )

    def add_list(title, items):

        content.append(
            Paragraph(title, styles["Heading2"])
        )

        if items:

            for item in items:

                content.append(
                    Paragraph(
                        "&#8226; " + html.escape(str(item)),
                        styles["Normal"]
                    )
                )

        else:

            content.append(
                Paragraph("None detected.", styles["Normal"])
            )

        content.append(Spacer(1, 10))

    add_list("Matched Skills", matched_skills)
    add_list("Missing Skills", missing_skills)
    add_list("Matched Keywords", matched_keywords)
    add_list("Missing Keywords", missing_keywords)

    content.append(
        Paragraph(
            f"Resume Section Completeness Indicator: {quality_score}/100",
            styles["Heading2"]
        )
    )

    section_rows = [
        ["Section", "Status"]
    ]

    for section, present in section_status.items():

        section_rows.append([
            section,
            "Present" if present else "Missing"
        ])

    for item, present in contact_status.items():

        section_rows.append([
            item,
            "Present" if present else "Missing"
        ])

    table = Table(
        section_rows,
        colWidths=[8 * cm, 5 * cm],
        repeatRows=1
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7)
        ])
    )

    content.append(table)

    content.append(Spacer(1, 15))

    add_list(
        "Personalized Recommendations",
        recommendations
    )

    doc.build(content)

    buffer.seek(0)

    return buffer


# ==================================================
# 13. DATABASE SAVE FUNCTION
# ==================================================

def save_analysis(
    job_role,
    match_score,
    job_skills,
    matched_skills
):

    with conn:

        cursor = conn.execute(
            """
            INSERT INTO analysis_history (
                job_role,
                analysis_date,
                match_score,
                required_skills,
                matched_skills,
                missing_skills
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                job_role,
                str(date.today()),
                match_score,
                len(job_skills),
                len(matched_skills),
                len(job_skills) - len(matched_skills)
            )
        )

        analysis_id = cursor.lastrowid

        for skill in job_skills:

            status = (
                "Matched"
                if skill in matched_skills
                else "Missing"
            )

            conn.execute(
                """
                INSERT INTO analysis_skills (
                    analysis_id,
                    skill,
                    status
                )
                VALUES (?, ?, ?)
                """,
                (
                    analysis_id,
                    skill,
                    status
                )
            )

    return analysis_id


# ==================================================
# 14. SIDEBAR
# ==================================================

st.sidebar.title("🎯 CareerMatch AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Resume Analyzer",
        "Job Recommendations",
        "Resume Bullet Improver",
        "Analysis History"
    ]
)


# ==================================================
# 15. HOME DASHBOARD
# ==================================================

if page == "Home":

    st.header("📊 Dashboard")

    history = pd.read_sql_query(
        "SELECT * FROM analysis_history ORDER BY id DESC",
        conn
    )

    if history.empty:

        st.info(
            "No analyses yet. Visit Resume Analyzer to get started."
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Analyses",
            len(history)
        )

        col2.metric(
            "Average Match",
            f"{history['match_score'].mean():.2f}%"
        )

        col3.metric(
            "Highest Match",
            f"{history['match_score'].max():.2f}%"
        )

        col4.metric(
            "Lowest Match",
            f"{history['match_score'].min():.2f}%"
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Match Score Distribution")

            fig = px.histogram(
                history,
                x="match_score",
                nbins=10
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Analysis Trend")

            trend_data = history.copy()

            trend_data["analysis_date"] = pd.to_datetime(
                trend_data["analysis_date"],
                errors="coerce"
            )

            trend_data = trend_data.dropna(
                subset=["analysis_date"]
            )

            trend = (
                trend_data
                .groupby("analysis_date")
                .size()
                .reset_index(name="Analyses")
            )

            fig = px.line(
                trend,
                x="analysis_date",
                y="Analyses",
                markers=True
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Overall Skill Analysis")

        matched = int(history["matched_skills"].sum())
        missing = int(history["missing_skills"].sum())

        if matched + missing > 0:

            skill_df = pd.DataFrame({
                "Status": ["Matched", "Missing"],
                "Count": [matched, missing]
            })

            fig = px.pie(
                skill_df,
                names="Status",
                values="Count"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Recent Analyses")

        st.dataframe(
            history.head(10),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.header("🎯 Individual Skill Gap Analytics")

    skill_history = pd.read_sql_query(
        "SELECT skill, status FROM analysis_skills",
        conn
    )

    if skill_history.empty:

        st.info(
            "Run a new analysis to populate individual skill analytics."
        )

    else:

        summary = (
            skill_history
            .groupby(["skill", "status"])
            .size()
            .unstack(fill_value=0)
        )

        if "Matched" not in summary.columns:
            summary["Matched"] = 0

        if "Missing" not in summary.columns:
            summary["Missing"] = 0

        summary["Total"] = (
            summary["Matched"] + summary["Missing"]
        )

        summary["Match Rate"] = (
            summary["Matched"] / summary["Total"] * 100
        ).round(2)

        summary = summary.reset_index()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Most Missing Skills")

            missing_data = summary[
                summary["Missing"] > 0
            ].sort_values("Missing")

            if not missing_data.empty:

                fig = px.bar(
                    missing_data,
                    x="Missing",
                    y="skill",
                    orientation="h"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.success("No missing skills recorded.")

        with col2:

            st.subheader("Skill Match Percentage")

            fig = px.bar(
                summary.sort_values("Match Rate"),
                x="Match Rate",
                y="skill",
                orientation="h",
                range_x=[0, 100]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.dataframe(
            summary.rename(
                columns={
                    "skill": "Skill",
                    "Matched": "Matched Count",
                    "Missing": "Missing Count",
                    "Total": "Total Occurrences"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("About CareerMatch AI")

    st.write("""
    CareerMatch AI helps job seekers analyze their resumes,
    identify missing skills and discover suitable career opportunities.

    **Features**
    - AI semantic resume matching
    - Skill gap analysis
    - Job description keyword extraction
    - Resume completeness checking
    - Personalized recommendations
    - Job role recommendations
    - Resume bullet point improvement
    - Analysis history
    - PDF, CSV and Excel reports

    **Technology Stack**

    Python, Streamlit, SQLite, Pandas, Scikit-learn,
    Sentence Transformers, Plotly, PyPDF and ReportLab.
    """)


# ==================================================
# 16. RESUME ANALYZER
# ==================================================

elif page == "Resume Analyzer":

    st.header("📄 Resume Analyzer")

    uploaded_file = st.file_uploader(
        "Upload Your Resume (PDF)",
        type=["pdf"],
        key="analyzer_pdf"
    )

    job_role = st.text_input(
        "Enter Job Role",
        placeholder="Example: Python Developer"
    )

    job_description = st.text_area(
        "Paste Job Description",
        height=220
    )

    analyze = st.button(
        "🚀 Analyze Resume",
        type="primary",
        use_container_width=True
    )

    if analyze:

        if uploaded_file is None:

            st.error("Please upload your resume.")

        elif not job_role.strip():

            st.error("Please enter the job role.")

        elif not job_description.strip():

            st.error("Please paste the job description.")

        else:

            try:

                with st.spinner(
                    "Analyzing resume using AI..."
                ):

                    resume_text = extract_pdf_text(
                        uploaded_file
                    )

                    if not resume_text.strip():

                        raise ValueError(
                            "Could not extract text from PDF. "
                            "Please upload a text-based PDF."
                        )

                    match_score = calculate_similarity(
                        resume_text,
                        job_description
                    )

                    job_skills = detect_skills(
                        job_description
                    )

                    resume_skills = detect_skills(
                        resume_text
                    )

                    matched_skills = [
                        skill for skill in job_skills
                        if skill in resume_skills
                    ]

                    missing_skills = [
                        skill for skill in job_skills
                        if skill not in resume_skills
                    ]

                    keywords = extract_keywords(
                        job_description
                    )

                    matched_keywords, missing_keywords = (
                        compare_keywords(
                            resume_text,
                            keywords
                        )
                    )

                    quality_score, section_status, contact_status = (
                        check_resume_sections(resume_text)
                    )

                    recommendations = generate_recommendations(
                        missing_skills,
                        missing_keywords,
                        section_status,
                        contact_status
                    )

                    analysis_id = save_analysis(
                        job_role,
                        match_score,
                        job_skills,
                        matched_skills
                    )

                    st.session_state["resume_skills"] = resume_skills

                    st.session_state["last_analysis"] = {
                        "job_role": job_role,
                        "match_score": match_score,
                        "matched_skills": matched_skills,
                        "missing_skills": missing_skills,
                        "matched_keywords": matched_keywords,
                        "missing_keywords": missing_keywords,
                        "quality_score": quality_score,
                        "section_status": section_status,
                        "contact_status": contact_status,
                        "recommendations": recommendations,
                        "analysis_id": analysis_id
                    }

                    st.session_state["resume_text"] = resume_text

                st.success("Analysis completed successfully!")

            except Exception as error:

                st.error(f"Error: {error}")

    if "last_analysis" in st.session_state:

        result = st.session_state["last_analysis"]

        st.divider()

        st.subheader("🎯 Resume Match Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Semantic Match",
            f"{result['match_score']}%"
        )

        col2.metric(
            "Section Completeness",
            f"{result['quality_score']}/100"
        )

        st.progress(result["match_score"] / 100)

        st.caption(
            "Semantic similarity is not a hiring probability "
            "or a certified ATS score."
        )

        st.divider()

        st.subheader("💻 Skill Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Required Skills",
            len(result["matched_skills"]) +
            len(result["missing_skills"])
        )

        col2.metric(
            "Matched Skills",
            len(result["matched_skills"])
        )

        col3.metric(
            "Missing Skills",
            len(result["missing_skills"])
        )

        left, right = st.columns(2)

        with left:

            st.markdown("**✅ Matched Skills**")

            for skill in result["matched_skills"]:
                st.success(skill)

            if not result["matched_skills"]:
                st.write("No matched skills.")

        with right:

            st.markdown("**❌ Missing Skills**")

            for skill in result["missing_skills"]:
                st.error(skill)

            if not result["missing_skills"]:
                st.success("No missing skills!")

        st.caption(
            "Skill matching uses the supported skill dictionary "
            "and alternative names."
        )

        st.divider()

        st.subheader("🔑 Keyword Analysis")

        left, right = st.columns(2)

        with left:

            st.markdown("**Matched Keywords**")

            for keyword in result["matched_keywords"]:
                st.success(keyword)

            if not result["matched_keywords"]:
                st.write("No matched keywords.")

        with right:

            st.markdown("**Missing Keywords**")

            for keyword in result["missing_keywords"]:
                st.warning(keyword)

            if not result["missing_keywords"]:
                st.success("No missing keywords!")

        st.divider()

        st.subheader("📋 Resume Section Check")

        for section, present in result["section_status"].items():

            if present:
                st.success(f"{section}: Present")
            else:
                st.warning(f"{section}: Missing")

        st.subheader("Contact Information")

        for item, present in result["contact_status"].items():

            if present:
                st.success(f"{item}: Present")
            else:
                st.warning(f"{item}: Missing")

        st.divider()

        st.subheader("💡 Personalized Recommendations")

        for recommendation in result["recommendations"]:
            st.info(recommendation)

        st.divider()

        st.success(
            f"Analysis #{result['analysis_id']} saved."
        )

        pdf_file = generate_pdf_report(
            result["job_role"],
            result["match_score"],
            result["matched_skills"],
            result["missing_skills"],
            result["matched_keywords"],
            result["missing_keywords"],
            result["quality_score"],
            result["section_status"],
            result["contact_status"],
            result["recommendations"]
        )

        st.download_button(
            "📥 Download PDF Report",
            data=pdf_file,
            file_name="CareerMatch_AI_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# ==================================================
# 17. JOB ROLE RECOMMENDATIONS
# ==================================================

elif page == "Job Recommendations":

    st.header("💼 AI-Based Job Role Recommendations")

    st.write(
        "Discover job roles that match the skills detected in your resume."
    )

    if "resume_skills" not in st.session_state:

        st.warning(
            "Please upload and analyze your resume first "
            "from the Resume Analyzer page."
        )

    else:

        resume_skills = st.session_state["resume_skills"]

        st.subheader("Your Detected Skills")

        if resume_skills:
            st.write(", ".join(resume_skills))
        else:
            st.warning("No supported skills were detected in your resume.")

        role_results = recommend_job_roles(resume_skills)

        st.divider()

        st.subheader("🏆 Top 5 Recommended Job Roles")

        for index, result in enumerate(role_results[:5], start=1):

            with st.container(border=True):

                st.subheader(
                    f"{index}. {result['Role']}"
                )

                st.metric(
                    "Skill Match Percentage",
                    f"{result['Match Percentage']}%"
                )

                st.progress(
                    result["Match Percentage"] / 100
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("**Matched Skills**")

                    for skill in result["Matched Skills"]:
                        st.success(skill)

                    if not result["Matched Skills"]:
                        st.write("No matched skills.")

                with col2:

                    st.markdown("**Skills to Develop**")

                    for skill in result["Missing Skills"]:
                        st.warning(skill)

                    if not result["Missing Skills"]:
                        st.success("All listed skills matched!")

                if result["Missing Skills"]:

                    with st.expander("Learning Suggestions"):

                        for skill in result["Missing Skills"]:

                            st.write(
                                f"**{skill.title()}**: "
                                + skill_recommendations.get(
                                    skill,
                                    f"Learn {skill}."
                                )
                            )

        st.divider()

        st.subheader("📊 Compare All Job Roles")

        role_df = pd.DataFrame([
            {
                "Job Role": result["Role"],
                "Match Percentage": result["Match Percentage"]
            }
            for result in role_results
        ])

        fig = px.bar(
            role_df.sort_values(
                "Match Percentage",
                ascending=True
            ),
            x="Match Percentage",
            y="Job Role",
            orientation="h",
            range_x=[0, 100],
            title="Resume Skill Match Across Job Roles"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "These recommendations use skill overlap with predefined "
            "role profiles. They are not predictions of hiring success."
        )


# ==================================================
# 18. RESUME BULLET IMPROVER
# ==================================================

elif page == "Resume Bullet Improver":

    st.header("✍️ AI Resume Bullet Point Improver")

    st.write("""
    Improve your project and experience descriptions with stronger
    action verbs, clearer wording and relevant job-description keywords.
    """)

    uploaded_file = st.file_uploader(
        "Upload Resume PDF to Extract Bullet Points (Optional)",
        type=["pdf"],
        key="improver_pdf"
    )

    extracted_bullets = []

    if uploaded_file is not None:

        try:

            resume_text = extract_pdf_text(uploaded_file)

            extracted_bullets = extract_bullet_points(
                resume_text
            )

            if extracted_bullets:

                st.success(
                    f"Extracted {len(extracted_bullets)} possible bullet points."
                )

            else:

                st.warning(
                    "No suitable bullet points detected. "
                    "You can paste your bullet point manually."
                )

        except Exception as error:

            st.error(f"PDF extraction error: {error}")

    st.divider()

    st.subheader("Enter Your Resume Bullet Point")

    if extracted_bullets:

        selected_bullet = st.selectbox(
            "Choose a bullet point from your resume",
            extracted_bullets
        )

    else:

        selected_bullet = ""

    original_bullet = st.text_area(
        "Original Bullet Point",
        value=selected_bullet,
        height=120,
        placeholder=(
            "Example: Worked on a machine learning project "
            "using Python and SQL."
        )
    )

    job_description = st.text_area(
        "Paste Target Job Description (Optional)",
        height=150,
        placeholder=(
            "Paste the job description to identify relevant keywords."
        )
    )

    improve_button = st.button(
        "✨ Improve Bullet Point",
        type="primary",
        use_container_width=True
    )

    if improve_button:

        if not original_bullet.strip():

            st.error("Please enter a bullet point.")

        else:

            improved = improve_bullet_point(
                original_bullet
            )

            matched_keywords, missing_keywords = get_bullet_keywords(
                original_bullet,
                job_description
            )

            st.session_state["improved_bullet"] = improved
            st.session_state["original_bullet"] = original_bullet
            st.session_state["bullet_matched_keywords"] = matched_keywords
            st.session_state["bullet_missing_keywords"] = missing_keywords

    if "improved_bullet" in st.session_state:

        st.divider()

        st.subheader("✅ Improved Resume Bullet Point")

        st.code(
            st.session_state["improved_bullet"],
            language="text"
        )

        st.button(
            "📋 Copy-ready text",
            disabled=True,
            help="Select and copy the text displayed above."
        )

        st.divider()

        st.subheader("📊 Bullet Point Comparison")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Original Version**")

            st.write(
                st.session_state["original_bullet"]
            )

        with col2:

            st.markdown("**Improved Version**")

            st.write(
                st.session_state["improved_bullet"]
            )

        matched = st.session_state["bullet_matched_keywords"]
        missing = st.session_state["bullet_missing_keywords"]

        if job_description.strip():

            st.divider()

            st.subheader("🔑 Job Description Keyword Check")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Keywords already present**")

                if matched:

                    for keyword in matched:
                        st.success(keyword)

                else:

                    st.write("No matching keywords detected.")

            with col2:

                st.markdown("**Other relevant JD keywords**")

                if missing:

                    for keyword in missing[:10]:
                        st.warning(keyword)

                else:

                    st.success("All extracted keywords were detected.")

            st.info(
                "Only add a missing keyword if it genuinely describes "
                "your work or skills. Do not add technologies or "
                "achievements you have not used."
            )

        st.divider()

        st.subheader("💡 Tips to Make This Bullet Stronger")

        st.write("""
        - Mention what you actually built or accomplished.
        - Add the technologies you genuinely used.
        - Explain the result or impact of your work.
        - Include measurable results only when you have real evidence.
        - Start with a strong action verb.
        """)

        st.caption(
            "This version uses rule-based rewriting and keyword checks. "
            "Review the wording to ensure it accurately represents your work."
        )


# ==================================================
# 19. ANALYSIS HISTORY
# ==================================================

elif page == "Analysis History":

    st.header("📚 Analysis History")

    history = pd.read_sql_query(
        """
        SELECT *
        FROM analysis_history
        ORDER BY id DESC
        """,
        conn
    )

    if history.empty:

        st.info("No analysis history available.")

    else:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download CSV",
            data=csv_data,
            file_name="career_match_history.csv",
            mime="text/csv"
        )

        excel_buffer = BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            history.to_excel(
                writer,
                index=False,
                sheet_name="Analysis History"
            )

        excel_buffer.seek(0)

        st.download_button(
            "📥 Download Excel",
            data=excel_buffer,
            file_name="career_match_history.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Analyses",
            len(history)
        )

        col2.metric(
            "Average Match",
            f"{history['match_score'].mean():.2f}%"
        )

        col3.metric(
            "Highest Match",
            f"{history['match_score'].max():.2f}%"
        )

        st.divider()

        st.subheader("Individual Skill Records")

        skill_history = pd.read_sql_query(
            """
            SELECT analysis_id, skill, status
            FROM analysis_skills
            ORDER BY analysis_id DESC
            """,
            conn
        )

        if not skill_history.empty:

            st.dataframe(
                skill_history,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No individual skill records available.")


# ==================================================
# 20. CLOSE DATABASE
# ==================================================

conn.close()
