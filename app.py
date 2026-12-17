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
class MissingSkill(BaseModel):
    skill: str
    why_it_matters: str
    how_to_fix: str


class BulletRewrite(BaseModel):
    original: str
    rewritten: str


class MatchResult(BaseModel):
    match_score: int
    verdict: str
    matched_skills: list[str]
    missing_skills: list[MissingSkill]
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

PROMPT = """You are an experienced campus-placement recruiter and resume coach.
Compare the candidate's RESUME with the JOB DESCRIPTION and respond ONLY with JSON
matching this exact structure:

{{
  "match_score": <integer 0-100, how well the resume fits the JD today>,
  "verdict": "<one sentence summary of the fit>",
  "matched_skills": ["<skill/requirement from the JD that the resume clearly shows>", ...],
  "missing_skills": [
    {{"skill": "<JD requirement missing or weak in resume>", "why_it_matters": "<one line>", "how_to_fix": "<one practical line>"}}
  ],
  "bullet_rewrites": [
    {{"original": "<an existing bullet from the resume>", "rewritten": "<stronger version tailored to this JD>"}}
  ],
  "interview_questions": ["<likely interview question for this role, based on the JD and the resume>", ...]
}}

Rules:
- Give exactly 3 bullet_rewrites and exactly 5 interview_questions.
- Give at most 8 matched_skills and at most 6 missing_skills, most important first.
- In rewrites, NEVER invent experience, numbers, tools or results that are not in the resume.
  If a metric would help, write a placeholder like [X%] so the candidate fills in the real number.
- Use action verbs and keep each rewritten bullet under 30 words.
- Be honest with the score: a generic resume for a specialised role should not score above 60.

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
                        temperature=0.3,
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

    # --- Score ---
    score = int(result.get("match_score", 0))
    st.divider()
    c1, c2 = st.columns([1, 2])
    c1.metric("Match score", f"{score}/100")
    c2.markdown(f"### {score_label(score)}")
    c2.write(result.get("verdict", ""))
    st.progress(min(max(score, 0), 100) / 100)

    # --- Skills ---
    left, right = st.columns(2)
    with left:
        st.subheader("✅ You already show")
        for s in result.get("matched_skills", []):
            st.markdown(f"- {s}")
    with right:
        st.subheader("⚠️ Missing or weak")
        for m in result.get("missing_skills", []):
            with st.expander(m.get("skill", "")):
                st.markdown(f"**Why it matters:** {m.get('why_it_matters', '')}")
                st.markdown(f"**How to fix:** {m.get('how_to_fix', '')}")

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

st.caption("Built by Satvik · Feedback welcome")
