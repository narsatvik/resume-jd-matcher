"""Resume <-> Job Description Matcher
A small AI tool that helps students tailor their resume to a specific job description.
Built with Streamlit + Google Gemini API (free tier).
"""

import json
import re
import time

import docx
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel
from pypdf import PdfReader


# ---------- Output format the AI must follow ----------
class Requirement(BaseModel):
    requirement: str          # one requirement taken from the JD
    importance: str           # "must_have" or "nice_to_have"
    evidence_level: str       # "strong", "partial" or "none"
    evidence: str             # short exact quote from the resume, or "" if none
    how_to_fix: str           # one practical line (empty if strong)


class BulletRewrite(BaseModel):
    original: str
    rewritten: str


class MatchResult(BaseModel):
    is_resume: bool
    is_job_description: bool
    role_title: str
    requirements: list[Requirement]
    summary: str
    bullet_rewrites: list[BulletRewrite]
    interview_questions: list[str]


class BadAIResponse(Exception):
    """The model answered, but not in a format we can read."""

# ---------- Config ----------
st.set_page_config(page_title="Resume ↔ JD Matcher", page_icon="🎯", layout="centered")

# Copy the exact model ID from Google AI Studio and put it in secrets as GEMINI_MODEL.
MODEL = st.secrets.get("GEMINI_MODEL", "gemini-flash-latest")
FEEDBACK_URL = st.secrets.get("FEEDBACK_URL", "")
# Backup models used automatically if the main one is overloaded (503) or rate-limited (429).
FALLBACK_MODELS = list(st.secrets.get("FALLBACK_MODELS", ["gemini-flash-latest", "gemini-3.5-flash"]))
MAX_RESUME_CHARS = 15000
MAX_JD_CHARS = 8000

PROMPT = """You are a strict campus-placement recruiter screening resumes.
Compare the candidate's RESUME with the JOB DESCRIPTION. Work step by step:

STEP 1: Validate the inputs.
- is_resume: true only if the RESUME text is a person's resume/CV (education, skills, projects or experience).
- is_job_description: true only if the JOB DESCRIPTION is a real job/internship posting (a role with
  responsibilities or requirements). Random documents, articles, notes or resumes are NOT job descriptions.
- If either is false, return empty lists and a one-line summary explaining what is wrong.

STEP 2: role_title = the job title from the JD.

STEP 3: Extract 6 to 12 requirements FROM THE JOB DESCRIPTION ONLY (skills, tools, experience, education,
domain knowledge). Mark each "must_have" (required / essential / minimum qualification) or "nice_to_have"
(preferred / bonus / plus). If the JD doesn't say, core skills of the role are must_have.

STEP 4: For each requirement, judge the evidence in the RESUME, strictly:
- "strong": the resume shows the candidate actually USED this in a project, internship, job or achievement.
- "partial": only listed in a skills section, a course/certificate, or a closely related but different skill.
- "none": not in the resume. Do NOT assume or infer skills that are not written.
- evidence: copy a short EXACT phrase (max 15 words) from the resume that proves it. If you cannot quote
  the resume, evidence_level MUST be "none" and evidence must be "".
- how_to_fix: for partial/none, one practical line (a project, course, or how to show it). Empty for strong.

STEP 5:
- summary: 1-2 honest sentences on the fit and the single biggest gap.
- bullet_rewrites: exactly 3. Take existing resume bullets and tailor them to this JD. NEVER invent experience,
  numbers, tools or results; use placeholders like [X%] for numbers the candidate must fill in.
  Keep each under 30 words and start with an action verb.
- interview_questions: exactly 5 likely questions for this role, based on the JD and the resume's gaps.

Be strict. A fresher's resume rarely has "strong" evidence for everything. Do not be generous.

RESUME:
\"\"\"{resume}\"\"\"

JOB DESCRIPTION:
\"\"\"{jd}\"\"\"
"""


# ---------- Helpers ----------
def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


JD_FILE_TYPES = ["pdf", "docx", "txt", "png", "jpg", "jpeg", "webp"]
ATTACHED_JD_NOTE = "(The job description is in the attached file. Read it from there.)"


def read_jd_file(uploaded_file):
    """Return (text, attachment). Attachment is (bytes, mime) when Gemini should read the file itself."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        text = extract_pdf_text(uploaded_file)
        if len(text) >= 100:
            return text, None
        return "", (uploaded_file.getvalue(), "application/pdf")  # scanned PDF: let Gemini read it
    if name.endswith(".docx"):
        d = docx.Document(uploaded_file)
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts).strip(), None
    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore").strip(), None
    # Images (screenshots of a JD): Gemini reads them directly
    return "", (uploaded_file.getvalue(), uploaded_file.type or "image/png")


RETRYABLE_CODES = {429, 500, 503, 504}   # rate limit / server overloaded / temporary errors


def parse_response(response) -> dict:
    """Turn a Gemini response into a dict, cleaning up common formatting problems."""
    # 1. Best case: the SDK already parsed it against MatchResult
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, MatchResult):
        return parsed.model_dump()

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        reason = ""
        try:
            reason = str(response.candidates[0].finish_reason)
        except Exception:
            pass
        raise BadAIResponse(f"Empty reply from the model {reason}")

    # 2. Strip ```json fences and anything before the first { / after the last }
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    try:
        return MatchResult.model_validate(json.loads(text)).model_dump()
    except Exception as e:
        print("\n----- Unreadable AI reply (first 800 chars) -----\n", text[:800], "\n-----\n")
        raise BadAIResponse(str(e)[:200]) from e


@st.cache_data(show_spinner=False, ttl=3600)
def analyse(resume: str, jd: str, model: str, jd_file: bytes | None = None, jd_mime: str | None = None) -> dict:
    """Call Gemini once per unique (resume, JD) pair; cached to save free-tier quota.
    If the main model is busy (503) or rate-limited (429), retry, then fall back to backup models."""
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    contents = [PROMPT.format(resume=resume[:MAX_RESUME_CHARS], jd=jd[:MAX_JD_CHARS])]
    if jd_file:
        contents.append(types.Part.from_bytes(data=jd_file, mime_type=jd_mime))

    models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_error = None
    for m in models_to_try:
        for attempt in range(2):                       # each model: try, wait, try once more
            try:
                response = client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=MatchResult,      # forces the exact output format
                        temperature=0.1,
                        max_output_tokens=8192,           # room for the full answer, so it isn't cut off
                    ),
                )
                return parse_response(response)
            except BadAIResponse as e:
                print(f"[{m}] attempt {attempt + 1}: unreadable reply -> {e}")
                last_error = e
            except errors.APIError as e:
                print(f"[{m}] attempt {attempt + 1}: API error {e.code} {e.message}")
                last_error = e
                if e.code not in RETRYABLE_CODES:
                    raise
                if attempt == 0:
                    time.sleep(2)
    raise last_error


IMPORTANCE_WEIGHT = {"must_have": 3, "nice_to_have": 1}
EVIDENCE_CREDIT = {"strong": 1.0, "partial": 0.4, "none": 0.0}
DOWNGRADE = {"strong": "partial", "partial": "none", "none": "none"}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", text.lower())


def verify_evidence(requirements: list[dict], resume: str) -> list[dict]:
    """Don't trust the AI blindly: the evidence quote must actually appear in the resume."""
    resume_words = set(_norm(resume).split())
    checked = []
    for r in requirements:
        r = dict(r)
        r["importance"] = r.get("importance") if r.get("importance") in IMPORTANCE_WEIGHT else "must_have"
        level = r.get("evidence_level") if r.get("evidence_level") in EVIDENCE_CREDIT else "none"
        words = [w for w in _norm(r.get("evidence", "")).split() if len(w) > 2]
        if level != "none":
            if not words:                                   # claims evidence but quotes nothing
                level = "none"
            else:
                overlap = sum(w in resume_words for w in words) / len(words)
                if overlap < 0.3:
                    level = "none"                          # quote isn't in the resume at all: made up
                elif overlap < 0.6:
                    level = DOWNGRADE[level]                # only loosely matches the resume
        r["evidence_level"] = level
        checked.append(r)
    return checked


def compute_score(requirements: list[dict]) -> tuple[int, str]:
    """Score = weighted share of JD requirements the resume proves. Calculated in code, not by the AI."""
    total = sum(IMPORTANCE_WEIGHT[r["importance"]] for r in requirements)
    if total == 0:
        return 0, ""
    earned = sum(IMPORTANCE_WEIGHT[r["importance"]] * EVIDENCE_CREDIT[r["evidence_level"]] for r in requirements)
    score = round(100 * earned / total)

    musts = [r for r in requirements if r["importance"] == "must_have"]
    missing_musts = sum(r["evidence_level"] == "none" for r in musts)
    note = ""
    if musts:
        share_missing = missing_musts / len(musts)
        if share_missing >= 0.5 and score > 35:
            score, note = 35, f"Capped at 35: {missing_musts} of {len(musts)} must-have requirements are missing."
        elif share_missing >= 0.25 and score > 60:
            score, note = 60, f"Capped at 60: {missing_musts} of {len(musts)} must-have requirements are missing."
    return score, note


def score_label(score: int) -> str:
    if score >= 75:
        return "🟢 Strong match"
    if score >= 50:
        return "🟡 Decent match: tailor it before applying"
    return "🔴 Weak match: needs real changes"


# ---------- UI ----------
st.title("🎯 Resume ↔ JD Matcher")
st.caption("Upload your resume, paste a job description, and see how to tailor your resume for it.")

st.warning(
    "**Privacy:** remove your phone number, email and address from the PDF before uploading. "
    "Text is sent to Google's Gemini API (free tier) for analysis and is not stored by this app.",
    icon="🔒",
)

resume_file = st.file_uploader("1. Upload your resume (PDF)", type=["pdf"])
st.markdown("**2. Add the job description**")
jd_tab_paste, jd_tab_upload = st.tabs(["📋 Paste text", "📎 Upload file"])
with jd_tab_paste:
    jd_pasted = st.text_area("Paste the job description", height=220, label_visibility="collapsed",
                             placeholder="Paste the full JD here: role, responsibilities, requirements…")
with jd_tab_upload:
    jd_upload = st.file_uploader("Upload the JD as PDF, Word, text, or a screenshot",
                                 type=JD_FILE_TYPES, key="jd_file")
    st.caption("Screenshots work too, e.g. a JD shared on WhatsApp or the placement portal.")

if st.button("Analyse my fit", type="primary", use_container_width=True):
    if not resume_file:
        st.error("Please upload your resume PDF.")
        st.stop()

    # Uploaded JD file takes priority; pasted text is used otherwise.
    jd_text, jd_attachment = jd_pasted.strip(), None
    if jd_upload:
        try:
            jd_text, jd_attachment = read_jd_file(jd_upload)
        except Exception:
            st.error("Couldn't read that JD file. Try a different format, or paste the text instead.")
            st.stop()
    if not jd_attachment and len(jd_text) < 100:
        st.error("Please add a full job description: paste it or upload a file (at least a few lines).")
        st.stop()

    resume_text = extract_pdf_text(resume_file)
    if len(resume_text) < 200:
        st.error("Couldn't read text from this PDF. It may be a scanned image. Try exporting your resume "
                 "again as a PDF from Word or Google Docs.")
        st.stop()

    with st.spinner("Reading your resume against the JD…"):
        try:
            result = analyse(
                resume_text,
                jd_text or ATTACHED_JD_NOTE,
                MODEL,
                jd_attachment[0] if jd_attachment else None,
                jd_attachment[1] if jd_attachment else None,
            )
        except errors.APIError as e:
            if e.code in RETRYABLE_CODES:
                st.error("The AI service is busy right now (lots of people using it). "
                         "Please wait a minute and click Analyse again.")
            else:
                st.error(f"The AI service returned an error ({e.code}). Please try again shortly.")
            st.stop()
        except BadAIResponse:
            st.error("The AI couldn't produce a complete answer this time. Please click Analyse again "
                     "in a few seconds.")
            st.stop()

    st.session_state["runs"] = st.session_state.get("runs", 0) + 1

    # --- Input checks ---
    if not result.get("is_resume"):
        st.error("The uploaded resume doesn't look like a resume. Please upload your resume PDF.")
        st.stop()
    if not result.get("is_job_description"):
        st.error("The job description doesn't look like a real job posting. Please paste or upload the actual JD.")
        st.stop()
    reqs = verify_evidence(result.get("requirements", []), resume_text)
    if len(reqs) < 3:
        st.error("Couldn't find enough requirements in this job description. Try pasting the full JD text.")
        st.stop()

    # --- Score (calculated from evidence, not chosen by the AI) ---
    score, cap_note = compute_score(reqs)
    st.divider()
    if result.get("role_title"):
        st.caption(f"Role: **{result['role_title']}**")
    c1, c2 = st.columns([1, 2])
    c1.metric("Match score", f"{score}/100")
    c2.markdown(f"### {score_label(score)}")
    c2.write(result.get("summary", ""))
    st.progress(min(max(score, 0), 100) / 100)
    if cap_note:
        st.caption(f"⚠️ {cap_note}")
    with st.expander("How is this score calculated?"):
        st.markdown(
            "Each requirement in the JD is checked against your resume. **Must-haves count 3×**, nice-to-haves 1×. "
            "**Strong** evidence (you actually used it in a project/job) = full credit, **partial** (only listed "
            "in skills, or a related skill) = 40%, **none** = 0. Missing many must-haves caps the score. "
            "Evidence quotes are checked against your resume text."
        )

    # --- Requirement-by-requirement breakdown ---
    icon = {"strong": "✅", "partial": "🟡", "none": "❌"}
    tag = {"must_have": "Must-have", "nice_to_have": "Nice-to-have"}
    order = {"none": 0, "partial": 1, "strong": 2}
    shown = [r for r in reqs if r["evidence_level"] == "strong"]
    gaps = sorted([r for r in reqs if r["evidence_level"] != "strong"],
                  key=lambda r: (r["importance"] != "must_have", order[r["evidence_level"]]))

    left, right = st.columns(2)
    with left:
        st.subheader("✅ You clearly show")
        if not shown:
            st.write("Nothing with strong evidence yet. See the gaps on the right.")
        for r in shown:
            st.markdown(f"**{r['requirement']}** · _{tag[r['importance']]}_")
            st.caption(f"“{r.get('evidence', '')}”")
    with right:
        st.subheader("⚠️ Gaps to fix")
        for r in gaps:
            with st.expander(f"{icon[r['evidence_level']]} {r['requirement']} · {tag[r['importance']]}"):
                if r["evidence_level"] == "partial" and r.get("evidence"):
                    st.markdown(f"**Found only:** “{r['evidence']}”")
                st.markdown(f"**How to fix:** {r.get('how_to_fix', '') or 'Add a project or experience that shows this.'}")

    # --- Rewrites ---
    st.subheader("✍️ Bullet points, rewritten for this JD")
    st.caption("Replace any [X] placeholders with your real numbers. Never add claims that aren't true.")
    for i, b in enumerate(result.get("bullet_rewrites", []), 1):
        st.markdown(f"**{i}. Before:** {b.get('original', '')}")
        st.success(b.get("rewritten", ""))

    # --- Interview questions ---
    st.subheader("🎤 Likely interview questions")
    for i, q in enumerate(result.get("interview_questions", []), 1):
        st.markdown(f"{i}. {q}")

    # --- Feedback ---
    st.divider()
    if FEEDBACK_URL:
        st.link_button("💬 Was this useful? Give 30-second feedback", FEEDBACK_URL, use_container_width=True)

st.caption("Built by [Your Name] · Feedback welcome")
