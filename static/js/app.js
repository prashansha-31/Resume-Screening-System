document.addEventListener("DOMContentLoaded", () => {
  // ── Drag & Drop Resume Upload ────────────────────────────────────────────
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("resumeInput");
  const fileSelected = document.getElementById("fileSelected");
  const fileNameEl = document.getElementById("fileName");
  const fileSizeEl = document.getElementById("fileSize");
  const fileClearBtn = document.getElementById("fileClear");
  const form = document.getElementById("screenForm");
  const submitBtn = document.getElementById("submitBtn");
  const jdTextarea = document.getElementById("jobDescInput");
  const jdCounter = document.getElementById("jdCounter");

  const SAMPLE_JDS = {
    genai:
      "We are hiring a GenAI Developer with strong Python, LLM, LangChain, LangGraph, RAG, OpenAI, Prompt Engineering, FastAPI, REST API, Docker, and Git experience. Familiarity with PyTorch, Hugging Face, and PostgreSQL is a strong plus.",
    python:
      "Looking for a Backend Python Developer experienced in Python, Flask, Django, FastAPI, REST API, SQL, MySQL, PostgreSQL, Data Structures, Algorithms, OOP, Docker, and Git.",
    java:
      "Seeking a Java Backend Engineer proficient in Java, Spring Boot, Hibernate, REST API, MySQL, SQL, OOP, Data Structures, Algorithms, Docker, and CI/CD pipelines.",
    ml:
      "Hiring a Machine Learning Engineer skilled in Python, Machine Learning, Deep Learning, NLP, scikit-learn, Pandas, NumPy, PyTorch, TensorFlow, SQL, and AWS cloud deployment.",
  };

  function formatBytes(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function updateFileDisplay(file) {
    if (!file || !fileSelected) return;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    fileSelected.classList.add("visible");
  }

  function clearFile() {
    if (!fileInput || !fileSelected) return;
    fileInput.value = "";
    fileSelected.classList.remove("visible");
  }

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        updateFileDisplay(fileInput.files[0]);
      } else {
        clearFile();
      }
    });
  }

  if (fileClearBtn) {
    fileClearBtn.addEventListener("click", (e) => {
      e.preventDefault();
      clearFile();
    });
  }

  if (dropzone) {
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length > 0 && fileInput) {
        const dt = new DataTransfer();
        dt.items.add(files[0]);
        fileInput.files = dt.files;
        updateFileDisplay(files[0]);
      }
    });
  }

  // ── Sample JD Quick-Fill Chips ───────────────────────────────────────────
  function updateCounter() {
    if (!jdTextarea || !jdCounter) return;
    const len = jdTextarea.value.trim().length;
    jdCounter.textContent = `${len} chars`;
  }

  if (jdTextarea) {
    jdTextarea.addEventListener("input", updateCounter);
    updateCounter();
  }

  document.querySelectorAll("[data-sample-jd]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sample-jd");
      if (jdTextarea && SAMPLE_JDS[key]) {
        jdTextarea.value = SAMPLE_JDS[key];
        updateCounter();
        const screener = document.getElementById("screener");
        if (btn.hasAttribute("data-scroll") && screener) {
          screener.scrollIntoView({ behavior: "smooth", block: "center" });
        }
        jdTextarea.focus();
      }
    });
  });

  // ── Submit Loading State ─────────────────────────────────────────────────
  if (form && submitBtn) {
    form.addEventListener("submit", () => {
      submitBtn.classList.add("loading");
      submitBtn.disabled = true;
      const label = submitBtn.querySelector(".btn-label");
      if (label) {
        label.textContent = "Analyzing Resume...";
      }
    });
  }

  // ── Result Gauge Animation ───────────────────────────────────────────────
  const gaugeCircle = document.querySelector(".gauge-progress[data-score]");
  if (gaugeCircle) {
    const score = parseFloat(gaugeCircle.getAttribute("data-score")) || 0;
    const radius = parseFloat(gaugeCircle.getAttribute("r")) || 80;
    const circumference = 2 * Math.PI * radius;
    gaugeCircle.style.strokeDasharray = `${circumference}`;
    gaugeCircle.style.strokeDashoffset = `${circumference}`;
    requestAnimationFrame(() => {
      const targetOffset = circumference - (Math.min(100, Math.max(0, score)) / 100) * circumference;
      gaugeCircle.style.strokeDashoffset = `${targetOffset}`;
    });
  }
});
