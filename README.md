<div align="center">

<a id="readme-top"></a>

# 🎯 AI Resume Screening System

**Automated PDF Resume Evaluation & Candidate Shortlisting powered by Flask, TF-IDF, and Cosine Similarity**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%26%20NLP-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pdfminer.six](https://img.shields.io/badge/pdfminer.six-PDF%20Parser-D9534F?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://github.com/pdfminer/pdfminer.six)
[![Gunicorn](https://img.shields.io/badge/Gunicorn-WSGI%20Server-499848?style=for-the-badge&logo=gunicorn&logoColor=white)](https://gunicorn.org/)

<p>
  <a href="#overview">Overview</a> •
  <a href="#key-features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#scoring-methodology">Methodology</a> •
  <a href="#getting-started">Getting Started</a> •
  <a href="#deployment">Deployment</a> •
  <a href="#roadmap">Roadmap</a>
</p>

</div>

---

<a id="overview"></a>
## 📌 Overview

Recruiters and hiring managers often spend hours manually reviewing resumes to identify qualified candidates. The **AI Resume Screening System** streamlines this initial filtering stage by automatically parsing candidate resumes (`.pdf`), extracting relevant technical skills, comparing them against a target **Job Description (JD)** using **Natural Language Processing (NLP)**, and outputting a transparent **Match Score** along with an instant **Shortlisting Verdict**.

Built with a lightweight **Flask** backend and **scikit-learn**, the application is fast, easy to customize, and ready for production deployment via **Gunicorn**.

---

<a id="key-features"></a>
## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| 📄 **PDF Resume Parsing** | Extracts raw text directly from uploaded `.pdf` resumes using `pdfminer.six` and stores uploads in a dedicated `resumes/` directory. |
| 🧹 **Text Normalization** | Lowercases text, cleans punctuation while preserving technical symbols like `+` (e.g., `c++`), and normalizes whitespace. |
| 🧠 **Skill Extraction Engine** | Identifies and deduplicates relevant technical skills across 22 core programming, web, backend, database, and CS/ML keywords. |
| 📊 **TF-IDF & Cosine Similarity** | Converts extracted resume and JD skill profiles into TF-IDF feature vectors and calculates an objective match percentage (`0%–100%`). |
| 🛡️ **Safe Fallback Guardrail** | Gracefully returns `0.0%` when insufficient matching skills are detected, preventing empty-vocabulary errors during vectorization. |
| ✅ **Automated Shortlisting** | Applies a clear decision threshold — candidates scoring **`>= 50%`** are marked **Shortlisted**, while scores **`< 50%`** are marked **Not Shortlisted**. |
| 🚀 **Cloud-Ready Setup** | Ships with `Procfile` and `gunicorn` configured out of the box for instant deployment on Render, Railway, or Heroku. |

---

<a id="architecture"></a>
## 🏗️ Architecture & Workflow

```mermaid
flowchart TD
    A["👤 User Uploads PDF Resume and Pastes Job Description<br/>(GET / -> templates/index.html)"] --> B["📤 POST /predict<br/>(app.py)"]
    B --> C["💾 Save Uploaded PDF<br/>(resumes/filename.pdf)"]
    C --> D["📄 Extract Raw Text<br/>(pdfminer.high_level.extract_text)"]
    D --> E["🧹 Normalize Text<br/>(clean_text: lowercase and regex cleanup)"]
    E --> F["🔎 Extract and Deduplicate Skills<br/>(extract_skills against SKILLS list)"]
    F --> G{"🛡️ Safety Check<br/>len(resume_skills) ≥ 3<br/>AND len(jd_skills) ≥ 3?"}
    G -- "No" --> H["Return Score: 0.0%"]
    G -- "Yes" --> I["📐 TF-IDF Vectorization<br/>(TfidfVectorizer)"]
    I --> J["📈 Cosine Similarity × 100<br/>(rounded to 2 decimal places)"]
    H --> K{"⚖️ Decision Threshold<br/>Score ≥ 50%?"}
    J --> K
    K -- "Yes" --> L["✅ Shortlisted<br/>(templates/result.html)"]
    K -- "No" --> M["❌ Not Shortlisted<br/>(templates/result.html)"]
```

---

<a id="scoring-methodology"></a>
## 🧮 Scoring Methodology

The matching engine lives in [`resume_model.py`](./resume_model.py) and evaluates candidate fit in four stages:

1. **Text Cleaning (`clean_text`)**
   Converts input text to lowercase, strips non-alphanumeric characters (retaining `+` so skills like `c++` remain intact), and collapses consecutive whitespace.
2. **Skill Extraction (`extract_skills`)**
   Scans the cleaned text against the curated `SKILLS` vocabulary and deduplicates matched terms into a normalized skill string.
3. **TF-IDF Vectorization (`TfidfVectorizer`)**
   Transforms the resume skill string ($\mathbf{v}_{\text{resume}}$) and job description skill string ($\mathbf{v}_{\text{jd}}$) into numerical Term Frequency–Inverse Document Frequency vectors.
4. **Cosine Similarity (`cosine_similarity`)**
   Computes the cosine of the angle between the two skill vectors and scales the result to a percentage:

$$\text{Match Score (\%)} = \text{round}\left(\frac{\mathbf{v}_{\text{resume}} \cdot \mathbf{v}_{\text{jd}}}{\|\mathbf{v}_{\text{resume}}\| \, \|\mathbf{v}_{\text{jd}}\|} \times 100,\ 2\right)$$

### Decision Criteria

| Match Score | Screening Status |
| :---: | :--- |
| **`>= 50.00%`** | 🟢 **Shortlisted** |
| **`< 50.00%`** | 🔴 **Not Shortlisted** |

---

## 🏷️ Supported Skill Taxonomy

The screening model currently tracks **22 core technical skills** organized across 5 domains:

| Domain | Tracked Keywords |
| :--- | :--- |
| **Programming Languages** | `python`, `java`, `c++`, `c`, `javascript` |
| **Frontend & Web** | `html`, `css` |
| **Backend & Frameworks** | `flask`, `django`, `spring`, `spring boot`, `springboot`, `hibernate`, `rest api` |
| **Databases** | `sql`, `mysql`, `mongodb` |
| **CS Fundamentals & AI/ML** | `data structures`, `algorithms`, `machine learning`, `oop`, `object oriented programming` |

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.8+ | Core application and NLP logic |
| **Web Framework** | Flask | Routing, file uploads, and Jinja2 template rendering |
| **NLP & ML** | scikit-learn, `re`, NLTK | Text preprocessing, TF-IDF vectorization, and Cosine Similarity |
| **PDF Processing** | `pdfminer.six` | Extracting text content from PDF resumes |
| **Frontend** | HTML5 & Jinja2 | Resume upload form (`index.html`) and screening report (`result.html`) |
| **Production Server** | Gunicorn | WSGI HTTP server defined in `Procfile` |

---

## 📂 Project Structure

```text
Resume-Screening-System/
├── app.py                  # Flask application, routes (/ and /predict), upload handling & decision logic
├── resume_model.py         # Text cleaning, skill extraction, TF-IDF & cosine similarity engine
├── requirements.txt        # Python dependencies (flask, scikit-learn, nltk, pdfminer.six, gunicorn)
├── Procfile                # Process file for PaaS deployment (web: gunicorn app:app)
├── templates/
│   ├── index.html          # Upload form for PDF resume & job description input
│   ├── result.html         # Displays calculated Match Score (%) and Shortlisting Status
│   └── README.md           # Template folder note
├── resumes/                # Auto-created at runtime to store uploaded PDF resumes
└── README.md               # Project documentation
```

---

## 🌐 Application Routes

| Endpoint | Method | Request Payload | Response / Template |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | — | Renders [`templates/index.html`](./templates/index.html) with the resume upload & JD form |
| `/predict` | `POST` | `multipart/form-data`: `resume` (PDF file), `job_desc` (string) | Extracts text, computes match score, and renders [`templates/result.html`](./templates/result.html) with `score` and `status` |

---

<a id="getting-started"></a>
## 🚀 Getting Started

### Prerequisites

- **Python 3.8** or higher
- **pip** (Python package manager)
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/prashansha-31/Resume-Screening-System.git
cd Resume-Screening-System
```

### 2. Create & Activate a Virtual Environment

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

</details>

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application Locally

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

> **Production Mode (Linux/macOS):**
> ```bash
> gunicorn app:app
> ```

---

## 📖 Usage Guide

1. **Launch the App** — Visit `http://127.0.0.1:5000` in your browser.
2. **Upload Resume** — Select a text-based `.pdf` resume file using the file picker.
3. **Enter Job Description** — Paste the target job description into the text area.
4. **Analyze** — Click **Check Resume** to run the NLP screening pipeline.
5. **Review Result** — View the candidate's **Match Score (%)** and **Status** (`Shortlisted` or `Not Shortlisted`), then click **Check Another Resume** to evaluate the next applicant.

<details>
<summary><b>💡 Sample Job Description for Testing</b></summary>

```text
We are looking for a Backend Developer proficient in Python, Flask, REST API,
SQL, MySQL, Data Structures, Algorithms, OOP, and Machine Learning.
Experience with HTML, CSS, and JavaScript is a plus.
```

</details>

---

## 🔧 Customization

### Add or Modify Skills
Edit the `SKILLS` list in [`resume_model.py`](./resume_model.py) to tailor the screening engine to any domain (e.g., Data Science, Cloud/DevOps, Frontend, Cybersecurity):

```python
SKILLS = [
    "java", "python", "c++", "c", "javascript",
    "docker", "kubernetes", "aws", "react", "nodejs",
    # Add domain-specific skills here...
]
```

### Adjust the Shortlisting Threshold
Change the cutoff percentage in [`app.py`](./app.py) (`predict()` route):

```python
# Default threshold is 50%
status = "Shortlisted" if score >= 50 else "Not Shortlisted"
```

---

<a id="deployment"></a>
## ☁️ Deployment

The repository includes a ready-to-use [`Procfile`](./Procfile):

```procfile
web: gunicorn app:app
```

You can deploy directly to platforms like **Render**, **Railway**, or **Heroku**:

1. Connect the GitHub repository (`prashansha-31/Resume-Screening-System`).
2. Set the **Build Command** to:
   ```bash
   pip install -r requirements.txt
   ```
3. Set the **Start Command** to:
   ```bash
   gunicorn app:app
   ```

---

<a id="roadmap"></a>
## 🗺️ Roadmap

Planned improvements to take this project even further:

- [ ] **UI Enhancement** — Modern responsive interface with styled cards, progress bars, and drag-and-drop PDF upload.
- [ ] **Skill Gap Analysis** — Display matched skills alongside missing skills from the job description on `result.html`.
- [ ] **Multi-Format Support** — Add `.docx` and `.txt` resume parsing alongside `.pdf`.
- [ ] **Word-Boundary & Semantic Matching** — Upgrade substring matching with regex word boundaries (`\b`), lemmatization, and sentence-transformer embeddings.
- [ ] **Batch Screening & Ranking** — Allow uploading multiple resumes at once and exporting a ranked leaderboard (CSV/Excel).
- [ ] **Upload Hardening** — Validate file extensions, sanitize filenames with `werkzeug.utils.secure_filename`, and clean up temporary uploads automatically.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. **Fork** the repository.
2. Create a new feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Commit** your changes:
   ```bash
   git commit -m "Add your feature description"
   ```
4. **Push** to your branch:
   ```bash
   git push origin feature/your-feature-name
   ```
5. Open a **Pull Request**.

---

## 👩‍💻 Author

<div align="center">

**Prashansha Maheshwari**

[![GitHub](https://img.shields.io/badge/GitHub-@prashansha--31-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/prashansha-31)

*If you found this project helpful, please consider giving it a ⭐ on GitHub!*

<br/>

[⬆️ Back to Top](#readme-top)

</div>
