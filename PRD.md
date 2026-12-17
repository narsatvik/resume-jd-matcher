# PRD: Resume ↔ JD Matcher

**Author:** [Your Name] · **Status:** v1 (MVP) · **Date:** [date]

> Draft. Replace everything in [brackets] with your own words and numbers. Interviewers will ask about every line.

## 1. Problem
During placement season, students apply to many roles (PM, analyst, SDE, consulting) with **one generic resume**.
Recruiters and screening software look for role-specific skills and keywords, so generic resumes get filtered out early.
Students know they *should* tailor their resume for each job, but it takes 30–60 minutes per application and they don't know what to change.

**Evidence:** [e.g. "I asked 15 batchmates: 12 use the same resume for every role, 10 said they don't know what to change for a specific JD."]

## 2. Target user
- **Primary:** final/pre-final year students applying through campus placements and off-campus portals.
- **Their job-to-be-done:** "Before I hit apply, tell me how well I fit this role and exactly what to fix."

## 3. Goals and success metrics
| Type | Metric | Target (first 7 days) |
|---|---|---|
| Reach | Unique users who ran an analysis | 30+ |
| Value | % of feedback-form users rating it useful (4–5 / 5) | ≥ 50% |
| Retention | % of users who used it for 2+ job descriptions | ≥ 20% |
| Quality (guardrail) | Reports of invented or false claims in rewrites | 0 |

**North-star metric:** number of resumes that users actually tailored and submitted after using the tool (measured via feedback form).

## 4. Scope: v1 features
1. **Upload resume (PDF) + paste job description**
2. **Match score (0–100) + one-line verdict**
3. **Matched vs missing skills**, with why each missing skill matters and how to fix it
4. **3 bullet points rewritten** for the JD (never inventing experience; placeholders for real numbers)
5. **5 likely interview questions** for the role
6. **Feedback link** after results

## 5. Out of scope for v1 (and why)
- User accounts / saving history: adds friction and privacy risk; not needed to test value.
- Generating a full new resume: higher risk of made-up content; rewrites are enough to test the idea.
- Job recommendations: a different problem.
- Support for scanned or image PDFs: small share of users; the app shows a clear error instead.

## 6. User flow
Open link → read privacy note → upload PDF → paste JD → click **Analyse** → see score, skills, rewrites, questions → (optional) give feedback → try another JD.

## 7. Risks and mitigations
| Risk | Mitigation |
|---|---|
| AI invents experience in rewrites | Prompt forbids it; `[X%]` placeholders; on-screen reminder |
| Personal data in resumes | Privacy warning to remove phone, email and address; app stores nothing |
| Free-tier rate limits (~5–15 requests/min) | Cache repeat requests; friendly "try again in a minute" message |
| Inconsistent scores | Low temperature (0.3); score rubric in prompt; treat score as a guide, not a fact |

## 8. Launch plan
- Soft launch: 2–3 friends test it, fix obvious issues.
- Launch: share in [batch / hostel / club] WhatsApp groups with a short message + feedback form.
- Review feedback after 24 hours → ship one improvement (v1.1).

## 9. Results (fill in after launch)
- Users: [ ] · Feedback responses: [ ] · Useful rating: [ ]% · Used for 2+ JDs: [ ]%
- Top requests: [ ]
- What I changed in v1.1: [ ]
- What I'd build in v2: [ ]
