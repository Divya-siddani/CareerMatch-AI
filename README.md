# 🎯 CareerMatch AI – Resume Analyzer & Job Matcher

## 📌 About the Project

CareerMatch AI is an AI-powered resume analysis and job matching application developed using Python and Streamlit. It helps job seekers evaluate their resumes against job descriptions, identify skill gaps, discover suitable job roles, and improve their resume content.

The application uses Natural Language Processing (NLP) and Sentence Transformers to calculate semantic similarity between resumes and job descriptions.

## ✨ Features

- **Resume Analysis:** Upload PDF resumes and extract relevant information.
- **Semantic Matching:** Compare resumes with job descriptions using Sentence Transformers.
- **Skill Gap Analysis:** Identify matched and missing technical skills.
- **Keyword Extraction:** Extract important keywords from job descriptions.
- **Resume Quality Check:** Check important resume sections and contact information.
- **Job Recommendations:** Suggest suitable job roles based on detected skills.
- **Resume Bullet Improver:** Improve resume bullet points using rule-based suggestions.
- **Analysis History:** Store and review previous analysis results.
- **Dashboard:** Visualize match scores and skill-gap statistics.
- **Report Generation:** Download analysis reports in PDF, CSV and Excel formats.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Web application |
| Sentence Transformers | Semantic similarity |
| Scikit-learn | NLP and text processing |
| SQLite | Database management |
| Pandas | Data processing |
| Plotly | Data visualization |
| PyPDF | PDF text extraction |
| ReportLab | PDF report generation |

## ⚙️ How It Works

1. Upload a resume in PDF format.
2. Enter the job role and job description.
3. Extract text from the uploaded resume.
4. Generate semantic embeddings using Sentence Transformers.
5. Calculate resume and job description similarity.
6. Identify matched and missing skills.
7. Generate recommendations and downloadable reports.

## 📸 Application Screenshots

### Dashboard
![Dashboard](dashboard.png)

### Resume Analysis
![Resume Analysis](resume-analysis.png)

### Skill Match Count
![Skill Match Count](match-count.png)

### Job Recommendations
![Job Recommendations](job-recommendations.png)

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Divya-siddani/CareerMatch-AI.git
```

### 2. Navigate to the project directory

```bash
cd CareerMatch-AI
```

### 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

### 4. Run the application

```bash
py -m streamlit run app.py
```

The application will open in your browser.

## 📂 Project Structure

```text
CareerMatch-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
```

## 🎯 Project Objective

The main objective of CareerMatch AI is to simplify resume evaluation and help job seekers understand how well their skills and qualifications align with job requirements.

## 👩‍💻 Developed By

**Divya Siddani**

B.Tech – Computer Science and Engineering  
SASTRA Deemed University


**Live Application:** (https://careermatch-ai-divya.streamlit.app/)

## Application Screenshots

### Dashboard
![dashboard](dashboard.png)

### skill analysis
![skill analysis](skill analysis.png)

### Job Recommendations
![job recommendations](job recommendations.png)

### Match count
![match count](match count.png)
