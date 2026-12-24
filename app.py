from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
from resume_model import analyze_resume, SKILLS, format_skill
from pdfminer.high_level import extract_text
import os
import tempfile
import uuid

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# Folder to store uploaded resumes (fallback to system temp dir if read-only)
UPLOAD_FOLDER = "resumes"
try:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
except OSError:
    UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), "resumes")
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

FEATURED_SKILLS = [format_skill(s) for s in SKILLS[:24]]


@app.route("/")
def home():
    return render_template("index.html", featured_skills=FEATURED_SKILLS)


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, "static"),
        "favicon.svg",
        mimetype="image/svg+xml",
    )


@app.route("/predict", methods=["POST"])
def predict():
    resume = request.files.get("resume")
    job_desc = (request.form.get("job_desc") or "").strip()

    if not resume or not resume.filename:
        return render_template(
            "index.html",
            featured_skills=FEATURED_SKILLS,
            error="Please upload a PDF resume before screening.",
            job_desc=job_desc,
        ), 400

    original_name = secure_filename(resume.filename)
    if not original_name.lower().endswith(".pdf"):
        return render_template(
            "index.html",
            featured_skills=FEATURED_SKILLS,
            error="Unsupported file format. Please upload a valid .pdf resume.",
            job_desc=job_desc,
        ), 400

    if not job_desc:
        return render_template(
            "index.html",
            featured_skills=FEATURED_SKILLS,
            error="Please paste a job description to compare against.",
            job_desc=job_desc,
        ), 400

    unique_name = f"{uuid.uuid4().hex[:8]}_{original_name}"
    resume_path = os.path.join(UPLOAD_FOLDER, unique_name)

    try:
        resume.save(resume_path)
        resume_text = extract_text(resume_path) or ""
    except Exception:
        return render_template(
            "index.html",
            featured_skills=FEATURED_SKILLS,
            error="We couldn't read that PDF file. Please ensure it is a valid, text-based (non-encrypted) PDF.",
            job_desc=job_desc,
        ), 400
    finally:
        if os.path.exists(resume_path):
            try:
                os.remove(resume_path)
            except OSError:
                pass

    if not resume_text.strip():
        return render_template(
            "index.html",
            featured_skills=FEATURED_SKILLS,
            error="No selectable text was found in this PDF. Scanned image-only PDFs cannot be parsed.",
            job_desc=job_desc,
        ), 400

    analysis = analyze_resume(resume_text, job_desc)

    return render_template(
        "result.html",
        score=analysis["score"],
        status=analysis["status"],
        matched_skills=analysis["matched_skills"],
        missing_skills=analysis["missing_skills"],
        resume_skills=analysis["resume_skills"],
        jd_skills=analysis["jd_skills"],
        word_count=analysis["word_count"],
        resume_filename=original_name,
        job_desc_preview=job_desc[:280] + ("..." if len(job_desc) > 280 else ""),
    )


if __name__ == "__main__":
    app.run(debug=True)
