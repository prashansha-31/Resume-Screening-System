from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

SKILLS = [
    # Languages
    "python", "java", "c++", "c", "javascript", "typescript", "go", "rust", "r",
    # Web & Frameworks
    "html", "css", "react", "next.js", "nextjs", "node.js", "nodejs", "express",
    "flask", "django", "fastapi", "spring", "spring boot", "springboot", "hibernate",
    "rest api", "graphql", "tailwind",
    # Databases
    "sql", "mysql", "postgresql", "postgres", "mongodb", "redis", "sqlite",
    # AI / ML / GenAI
    "machine learning", "deep learning", "nlp", "natural language processing",
    "genai", "generative ai", "llm", "llms", "langchain", "langgraph", "rag",
    "openai", "hugging face", "transformers", "pytorch", "tensorflow",
    "scikit-learn", "pandas", "numpy", "computer vision", "prompt engineering",
    # CS Fundamentals & Cloud / DevOps
    "data structures", "algorithms", "oop", "object oriented programming",
    "docker", "kubernetes", "aws", "azure", "gcp", "git", "ci/cd", "linux",
]

# Canonical display labels for neat UI badges
DISPLAY_LABELS = {
    "c++": "C++",
    "c": "C",
    "r": "R",
    "html": "HTML",
    "css": "CSS",
    "sql": "SQL",
    "mysql": "MySQL",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mongodb": "MongoDB",
    "sqlite": "SQLite",
    "oop": "OOP",
    "rest api": "REST API",
    "graphql": "GraphQL",
    "nlp": "NLP",
    "genai": "GenAI",
    "generative ai": "Generative AI",
    "llm": "LLM",
    "llms": "LLMs",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "rag": "RAG",
    "openai": "OpenAI",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "numpy": "NumPy",
    "fastapi": "FastAPI",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "springboot": "Spring Boot",
    "aws": "AWS",
    "gcp": "GCP",
    "ci/cd": "CI/CD",
}


def format_skill(skill: str) -> str:
    return DISPLAY_LABELS.get(skill, skill.title())


def clean_text(text: str) -> str:
    """Lowercase text while preserving +, #, /, . for technical terms."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9+#/.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_skill_list(text: str) -> list[str]:
    """Return sorted unique skills matched using boundary-aware regex."""
    cleaned = clean_text(text)
    found = set()
    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, cleaned):
            found.add(skill)
    return sorted(found)


def extract_skills(text: str) -> str:
    """Return space-joined extracted skills (kept for backwards compatibility)."""
    return " ".join(extract_skill_list(text))


def analyze_resume(resume_text: str, job_desc: str) -> dict:
    """Compute similarity score and detailed skill breakdown."""
    resume_list = extract_skill_list(resume_text)
    jd_list = extract_skill_list(job_desc)

    resume_set = set(resume_list)
    jd_set = set(jd_list)

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)

    # Calculate TF-IDF cosine similarity: prefer skill vectors when both sides have skills,
    # and fall back to cleaned full-text similarity if the JD is very short (e.g. a role title).
    score = 0.0
    if resume_list and jd_list:
        tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w[\w+#.-]*\b")
        vectors = tfidf.fit_transform([" ".join(resume_list), " ".join(jd_list)])
        skill_sim = float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])
        # Blend TF-IDF cosine similarity with direct JD coverage for intuitive scoring
        coverage = len(matched) / len(jd_set)
        score = round((0.6 * skill_sim + 0.4 * coverage) * 100, 2)
    else:
        cleaned_resume = clean_text(resume_text)
        cleaned_jd = clean_text(job_desc)
        if len(cleaned_resume) >= 10 and len(cleaned_jd) >= 3:
            tfidf = TfidfVectorizer(stop_words="english")
            try:
                vectors = tfidf.fit_transform([cleaned_resume, cleaned_jd])
                score = round(float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0]) * 100, 2)
            except ValueError:
                score = 0.0

    score = max(0.0, min(100.0, score))
    status = "Shortlisted" if score >= 50 else "Not Shortlisted"

    return {
        "score": score,
        "status": status,
        "matched_skills": [format_skill(s) for s in matched],
        "missing_skills": [format_skill(s) for s in missing],
        "resume_skills": [format_skill(s) for s in resume_list],
        "jd_skills": [format_skill(s) for s in jd_list],
        "word_count": len(clean_text(resume_text).split()),
    }


def match_resume(resume_text: str, job_desc: str) -> float:
    """Return numeric match percentage (0-100)."""
    return analyze_resume(resume_text, job_desc)["score"]
