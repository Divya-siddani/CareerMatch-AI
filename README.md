# CareerMatch AI 🎯
### AI-Powered Resume Analysis and Job Matching System

CareerMatch AI is a Python-based web application that helps job seekers evaluate their resumes against job descriptions. It analyzes resume content, identifies matching and missing skills, calculates semantic similarity, and provides actionable suggestions to improve job readiness.

## 🚀 Features

- **Resume Analysis:** Upload a PDF resume and analyze it against a job description.
- **Semantic Matching:** Uses Sentence Transformers to calculate resume–job description similarity.
- **Skill Gap Analysis:** Identifies matched and missing technical skills.
- **Keyword Extraction:** Extracts important keywords from job descriptions.
- **Resume Recommendations:** Highlights missing resume sections and contact information.
- **Job Recommendations:** Suggests suitable job roles based on detected skills.
- **Resume Bullet Improver:** Provides rule-based suggestions to improve resume bullet points.
- **Analysis Dashboard:** Displays match scores, skill gaps, and analysis history.
- **Export Reports:** Download analysis reports in PDF, CSV, and Excel formats.
- **History Tracking:** Stores previous analyses using SQLite.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Database | SQLite |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| NLP | Sentence Transformers |
| PDF Processing | PyPDF |
| Visualization | Plotly |
| Report Generation | ReportLab |
| Excel Export | OpenPyXL |

## ⚙️ How It Works

1. Upload a resume in PDF format.
2. Paste the target job description.
3. Extract resume text from the uploaded PDF.
4. Generate sentence embeddings using Sentence Transformers.
5. Calculate semantic similarity between the resume and job description.
6. Detect matched and missing skills using a predefined skill dictionary.
7. Extract important job description keywords.
8. Generate recommendations and display analysis results.
9. Save the analysis in the SQLite database.

## 📂 Project Structure

```text
CareerMatch-AI/
│
├── app.py
├── career_match.db
├── requirements.txt
├── README.md
└── screenshots/
    ├── home.png
    ├── resume_analyzer.png
    ├── recommendations.png
    └── dashboard.png
```

## 💻 Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CareerMatch-AI
```

**2. Install dependencies**

```bash
py -m pip install -r requirements.txt
```

**3. Run the application**

```bash
py -m streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
streamlit
pandas
pypdf
scikit-learn
sentence-transformers
reportlab
openpyxl
plotly
```

## 🎯 Project Objective

The objective of CareerMatch AI is to simplify resume evaluation by helping job seekers understand how closely their resumes align with job requirements and identify areas for improvement.

## 🔮 Future Scope

- Expand the skill database.
- Support additional resume formats.
- Explore integration with generative AI for advanced resume suggestions.

## 👩‍💻 Author

**Divya Siddani**  
B.Tech – Computer Science and Engineering  
SASTRA Deemed University