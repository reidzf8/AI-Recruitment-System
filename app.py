import json
import datetime
import re
import ast
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

import streamlit as st
import seaborn as sns

# Amankan pemanggilan pustaka pypdf untuk ekstraksi teks PDF
try:
    import pypdf
except ImportError:
    pypdf = None

# ==========================================
# CONFIGURATION & PAGE LAYOUT
# ==========================================
st.set_page_config(page_title="AI Recruitment Dashboard - Kelompok 10", layout="wide")

# ==========================================
# PREMIUM SAAS CSS CUSTOMIZATION
# ==========================================
st.markdown("""
    <style>
    /* VARIABLES */
    :root {
        --primary-accent: #60A5FA;
        --success-color: #22C55E;
        --warning-color: #F59E0B;
        --danger-color: #EF4444;
        --border-color: rgba(255, 255, 255, 0.08);
        --card-bg: rgba(255, 255, 255, 0.02);
    }

    /* GLOBAL TYPOGRAPHY */
    .hero-title {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 2px;
        color: #F3F4F6;
    }
    .hero-subtitle {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 0.85rem;
        color: #9CA3AF;
        font-weight: 400;
        margin-top: 0;
        margin-bottom: 12px;
    }

    /* PREMIUM SAAS CARDS & CONTAINERS */
    .saas-card {
        background-color: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
    }
    .saas-subcard {
        background-color: rgba(255, 255, 255, 0.01);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }

    /* CUSTOM METRIC CARDS STYLE */
    .saas-metric-card {
        background-color: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 12px;
    }
    .saas-metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(96, 165, 250, 0.25);
        box-shadow: 0 6px 18px rgba(96, 165, 250, 0.08);
    }
    .saas-metric-value {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 22px;
        font-weight: 700;
        margin-top: 4px;
    }
    .saas-metric-label {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 10px;
        font-weight: 600;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* SECTION HEADERS */
    .section-header {
        font-size: 14px;
        font-weight: 700;
        color: var(--primary-accent);
        border-bottom: 1px solid var(--border-color);
        padding-bottom: 4px;
        margin-top: 10px;
        margin-bottom: 14px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* CHIPS / BADGES FOR SKILL TAGS */
    .saas-badge-matched {
        background-color: rgba(34, 197, 94, 0.1);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.15);
        padding: 3px 10px;
        margin: 2px;
        border-radius: 9999px;
        display: inline-block;
        font-size: 11px;
        font-weight: 500;
    }
    .saas-badge-missing {
        background-color: rgba(239, 68, 68, 0.1);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.15);
        padding: 3px 10px;
        margin: 2px;
        border-radius: 9999px;
        display: inline-block;
        font-size: 11px;
        font-weight: 500;
    }

    /* OVERRIDES STREAMLIT TABS */
    button[data-baseweb="tab"] {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #9CA3AF !important;
        border-bottom-width: 2px !important;
        border-bottom-color: transparent !important;
        background-color: transparent !important;
        transition: color 0.2s ease, border-color 0.2s ease !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--primary-accent) !important;
        border-bottom-color: var(--primary-accent) !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #E5E7EB !important;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# FUNGSI PEMBANTU (Helper Functions)
# ==========================================
def clean_text(text):
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def limit_text(text, max_chars):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rsplit(' ', 1)[0]
    return truncated + "..."

def analyze_skill_gap(candidate_skills, required_skills):
    if not required_skills:
        return [], [], 0.0

    cand_skills_set = {str(s).lower().strip() for s in candidate_skills}

    matched = []
    missing = []

    for skill in required_skills:
        skill_clean = str(skill).lower().strip()

        if skill_clean in cand_skills_set:
            matched.append(skill)
        else:
            missing.append(skill)

    match_pct = (len(matched) / len(required_skills)) * 100

    return matched, missing, round(match_pct, 2)

def format_bullet_string(bullet_str):
    if not bullet_str or pd.isna(bullet_str) or str(bullet_str).strip() == "":
        return "<p style='color: #6B7280; font-size: 13px; font-style: italic; margin: 0;'>Tidak ada data tercatat</p>"

    lines = bullet_str.split("\n")
    html = "<ul style='margin-top: 0; margin-bottom: 0; padding-left: 20px; line-height: 1.5; font-size: 13px; color: #D1D5DB;'>"
    for line in lines:
        cleaned_line = line.strip().lstrip("•").strip()
        if cleaned_line:
            html += f"<li>{cleaned_line}</li>"
    html += "</ul>"
    return html

def render_tags(tags_string, tag_type="matched"):
    if not tags_string or tags_string == "Tidak ada":
        return '<span style="color: #6B7280; font-style: italic; font-size: 11px;">Tidak ada</span>'
    tags = [t.strip() for t in tags_string.split(",")]
    css_class = "saas-badge-matched" if tag_type == "matched" else "saas-badge-missing"

    html = ""
    for tag in tags:
        html += f'<span class="{css_class}">{tag}</span>'
    return html

def style_plotly_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        font_color="#9CA3AF",
        title_font_color="#F3F4F6",
        title_font_size=13,
        margin=dict(l=30, r=15, t=40, b=30),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.03)",
        zeroline=False,
        linecolor="rgba(255,255,255,0.05)"
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.03)",
        zeroline=False,
        linecolor="rgba(255,255,255,0.05)"
    )
    return fig

# Parsing untuk data JSON CV pelamar baru yang diunggah
def parse_uploaded_json(uploaded_file):
    try:
        content = json.loads(uploaded_file.read().decode("utf-8"))
        participants = []
        if isinstance(content, list):
            if len(content) > 0 and "participants" in content[0]:
                for group in content:
                    participants.extend(group.get('participants', []))
            else:
                participants = content
        elif isinstance(content, dict):
            if "participants" in content:
                participants = content.get("participants", [])
            else:
                participants = [content]

        new_records = []
        for p in participants:
            cv = p.get('curriculumVitae', {})
            edu_list = cv.get('educationalBackgrounds', [])
            edu_info = edu_list[0] if edu_list else {}
            univ = limit_text(edu_info.get('institutionName', 'Unknown University'), 100)
            major = limit_text(edu_info.get('department', 'Unknown Major'), 100)
            ipk = edu_info.get('ipk', 0.0)

            work_list = cv.get('workExperiences', [])
            work_desc_raw = " ".join([w.get('description', '') for w in work_list if w.get('description')])
            work_desc = limit_text(work_desc_raw, 350)
            work_name = "\n".join([
                f"• {w.get('companyName', '').strip()} - {w.get('position', '').strip()}"
                for w in work_list if w.get('companyName') or w.get('position')
            ])

            skill_obj = cv.get('skill', {})
            hard_skills_list = skill_obj.get('hardSkillCategory', [])
            soft_skills_list = skill_obj.get('softSkill', [])
            if not isinstance(hard_skills_list, list): hard_skills_list = []
            if not isinstance(soft_skills_list, list): soft_skills_list = []

            hard_skills_raw = ", ".join(hard_skills_list)
            hard_skills = limit_text(hard_skills_raw, 150)
            skill_desc = limit_text(skill_obj.get('hardSkillDesc', ''), 200)

            project_list = cv.get('projectExperiences', [])
            project_name = "\n".join([
                f"• {proj.get('projectName', '').strip()}"
                for proj in project_list if proj.get('projectName')
            ])
            portfolio_desc_raw = " ".join([proj.get('description', '') for proj in project_list if proj.get('description')])
            portfolio_desc = limit_text(portfolio_desc_raw, 250)

            portfolio = cv.get("portfolio", {})
            portfolio_links = []
            if isinstance(portfolio, dict):
                portfolio_links = portfolio.get("portfolioLink", [])
            elif isinstance(portfolio, list):
                portfolio_links = portfolio
            if not isinstance(portfolio_links, list):
                portfolio_links = []
            port_link = "\n".join([f"• {str(link).strip()}" for link in portfolio_links if link])

            achievements_list = cv.get('achievements', [])
            achievement_desc_raw = " ".join([ach.get('description', '') for ach in achievements_list if ach.get('description')])
            achievement_desc = limit_text(achievement_desc_raw, 150)
            achievement_name = "\n".join([
                f"• {a.get('eventName', '').strip()} ({a.get('level', '').strip()}) - {a.get('accomplishment', '').strip()}"
                for a in achievements_list if a.get('eventName')
            ])

            org_list = cv.get('organizationExperiences', [])
            org_name = "\n".join([
                f"• {o.get('organizationName', '').strip()} - {o.get('position', '').strip()}"
                for o in org_list if o.get('organizationName') or o.get('position')
            ])

            target_role = p.get('internshipRole', {}).get('title', 'General')

            combined_resume_text = (
                f"Target Role: {target_role}. "
                f"Education: {univ} {major} (GPA: {ipk}). "
                f"Skills: {hard_skills}. Detail: {skill_desc}. "
                f"Experience: {work_desc}. "
                f"Portfolio: {portfolio_desc}. "
                f"Achievements: {achievement_desc}"
            )
            combined_resume_text = re.sub(r'\s+', ' ', combined_resume_text).strip()

            candidate_id = p.get('_id', 'manual_' + str(datetime.datetime.now().timestamp()))
            creation_date = datetime.datetime.now()

            new_records.append({
                "candidate_id": candidate_id,
                "name": p.get('name', 'N/A'),
                "target_role": target_role,
                "university": univ,
                "major": major,
                "ipk": ipk,
                "work_desc_only": work_desc,
                "hard_skills_list": hard_skills_list,
                "soft_skills_list": soft_skills_list,
                "work_name": work_name,
                "organization_name": org_name,
                "project_name": project_name,
                "achievement_name": achievement_name,
                "portfolio_link": port_link,
                "resume_corpus": combined_resume_text,
                "creation_date": creation_date
            })
        return new_records
    except Exception as e:
        st.error(f"Gagal memproses berkas JSON: {str(e)}")
        return None

# Safe parsing untuk mengekstrak teks dari berkas PDF CV mentah
def parse_uploaded_pdf(uploaded_file):
    if pypdf is None:
        st.error("Library 'pypdf' tidak terinstal di sistem Anda. Silakan jalankan 'pip install pypdf' terlebih dahulu.")
        return None
    try:
        reader = pypdf.PdfReader(uploaded_file)
        raw_text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                raw_text += page_text + "\n"

        cleaned_raw = re.sub(r'\s+', ' ', raw_text).strip()
        lines = [l.strip() for l in raw_text.split('\n') if l.strip()]
        name = lines[0].title() if lines else "Unknown Name"

        # Regex mendeteksi IPK pelamar dari teks
        ipk = 0.0
        ipk_match = re.search(r'([0-3]\.\d{2}|[0-4]\.\d{1,2})\s*/\s*4\.00', raw_text)
        if not ipk_match:
            ipk_match = re.search(r'(?:ipk|gpa)\s*[:\s-]*\s*([0-3]\.\d{2}|[0-4]\.\d{1,2})', raw_text.lower())

        if ipk_match:
            try:
                ipk = float(ipk_match.group(1))
            except:
                ipk = 0.0

        # Regex mendeteksi Universitas
        univ_match = re.search(
            r'(?:universitas|institut)\s+(.+?)(?=\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}|(?:\r?\n)|Department|Jurusan|Major|GPA|IPK|$)',
            raw_text,
            re.IGNORECASE
        )

        univ = univ_match.group(0).strip().title() if univ_match else "Unknown University"
        univ = limit_text(univ, 100)

        # Regex mendeteksi Jurusan
        major_match = re.search(
            r'(?:jurusan|departemen(?:\s+of)?|department(?:\s+of)?|major(?:\s+(?:of|in))?)\s*[:\-]?\s*([A-Za-z\s]+)',
            raw_text,
            re.IGNORECASE
        )

        major = major_match.group(1).strip().title() if major_match else "Unknown Major"
        major = limit_text(major, 100)

        hard_skills_found = []
        soft_skills_found = []

        soft_match = re.search(
            r"Soft\s*Skills\s*:\s*(.*?)(?=Hard\s*Skills\s*:|Languages\s*:|$)",
            cleaned_raw,
            re.IGNORECASE
        )

        if soft_match:
            soft_raw = soft_match.group(1).rstrip(".")
            soft_skills_found = [s.strip() for s in soft_raw.split(",") if s.strip()]

        hard_match = re.search(
            r"Hard\s*Skills\s*:\s*(.*?)(?=Experience|Projects|Education|Achievements|$)",
            cleaned_raw,
            re.IGNORECASE
        )

        if hard_match:
            hard_raw = hard_match.group(1).rstrip(".")
            hard_skills_found = [s.strip() for s in hard_raw.split(",") if s.strip()]

        url_matches = re.findall(r'https?://[^\s|]+', raw_text, re.IGNORECASE)

        portfolio = "Unknown Portfolio"

        for url in url_matches:
            if not re.search(r'linkedin\.com|github\.com', url, re.IGNORECASE):
                portfolio = url
                break

        achievement_match = re.search(
            r'(?:\d\.\d{2}\s*/\s*4\.00|(?:GPA|IPK)\s*[:\(]?\s*\d\.\d{2}\)?)(.*?)(?=\b(?:Work|Professional|Organi[sz]ational|Project)?\s*Experiences\b|$)',
            raw_text,
            re.IGNORECASE | re.DOTALL
        )

        achievement = achievement_match.group(1).strip() if achievement_match else ""
        achievement = limit_text(achievement, 2000)

        org_match = re.search(
            r'Organi[sz]ational\s+Experience\s*(.*?)(?=Skills\s*,?\s*Achievements\s*&?\s*Other|$)',
            raw_text,
            re.IGNORECASE | re.DOTALL
        )

        organization_summary = ""

        if org_match:
            org_text = org_match.group(1)

            lines = [l.strip() for l in org_text.splitlines() if l.strip()]
            bullets = []

            i = 0
            while i < len(lines) - 1:
                # Nama organisasi biasanya diikuti rentang tanggal
                if re.search(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b', lines[i]):
                    # Hilangkan tanggal dari nama organisasi
                    org_name = re.sub(
                        r'\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec).*',
                        '',
                        lines[i]
                    ).strip()

                    position = lines[i + 1].split('(')[0].strip()

                    bullets.append(f"• {org_name} - {position}")

                    i += 2
                else:
                    i += 1

            organization_summary = "\n".join(bullets)

        candidate_id = "pdf_" + str(datetime.datetime.now().timestamp())

        record = {
            "candidate_id": candidate_id,
            "name": name,
            "target_role": selected_role,
            "university": univ,
            "major": major,
            "ipk": ipk,
            "work_desc_only": cleaned_raw,
            "hard_skills_list": hard_skills_found,
            "soft_skills_list": soft_skills_found,
            "work_name": "• Extracted from PDF CV",
            "organization_name": organization_summary,
            "project_name": "",
            "achievement_name": achievement,
            "portfolio_link": portfolio,
            "resume_corpus": cleaned_raw,
            "creation_date": datetime.datetime.now()
        }
        return [record]
    except Exception as e:
        st.error(f"Gagal memproses berkas PDF: {str(e)}")
        return None

# ==========================================
# LOAD & CACHE DATA WITH AUTO-FALLBACK
# ==========================================
@st.cache_data
def load_processed_data():
    df_candidates = pd.read_pickle("df_candidates_final.pkl")
    res_embs = np.load("resume_embeddings.npy")
    work_embs = np.load("work_embeddings.npy")

    required_cols = ['work_name', 'organization_name', 'project_name', 'achievement_name', 'portfolio_link']
    missing_or_empty = False
    for col in required_cols:
        if col not in df_candidates.columns or df_candidates[col].isna().all() or (df_candidates[col] == "").all():
            missing_or_empty = True
            break

    return df_candidates, res_embs, work_embs

# Load data awal
# Pastikan variabel selalu didefinisikan sebelum try/except agar tidak terjadi NameError saat proses load gagal
# untuk alasan selain FileNotFoundError.
df_candidates_static = pd.DataFrame()
all_res_embs_static = np.array([])
all_work_embs_static = np.array([])

try:
    df_candidates_static, all_res_embs_static, all_work_embs_static = load_processed_data()
except FileNotFoundError:
    st.error("File data (.pkl/.npy) tidak ditemukan. Pastikan sudah menjalankan proses simpan di notebook.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat data awal: {str(e)}")
    st.stop()

# Inisialisasi basis data interaktif di session_state untuk mendukung upload secara persisten
if 'df_candidates' not in st.session_state or 'all_res_embs' not in st.session_state or 'all_work_embs' not in st.session_state:
    if df_candidates_static.empty:
        st.error("Dataset utama kosong atau gagal dimuat. Periksa file df_candidates_final.pkl dan embedding yang diproses.")
        st.stop()
    st.session_state.df_candidates = df_candidates_static.copy()
    st.session_state.all_res_embs = all_res_embs_static.copy()
    st.session_state.all_work_embs = all_work_embs_static.copy()

# Penyesuaian nama variabel agar data input uploader menyatu mulus secara global
df_candidates = st.session_state.df_candidates
all_res_embs = st.session_state.all_res_embs
all_work_embs = st.session_state.all_work_embs

# Pembersihan Nilai Kosong (NaN Sanitization)
# Dukung dataset lama/berbeda yang mungkin tidak punya kolom resume_corpus
if 'resume_corpus' not in df_candidates.columns:
    if 'cleaned_resume' in df_candidates.columns:
        df_candidates['resume_corpus'] = df_candidates['cleaned_resume'].fillna("").astype(str)
    elif 'work_desc_only' in df_candidates.columns:
        df_candidates['resume_corpus'] = df_candidates['work_desc_only'].fillna("").astype(str)
    else:
        text_columns = [col for col in ['name', 'target_role', 'university', 'major', 'work_name', 'organization_name', 'project_name', 'achievement_name', 'portfolio_link'] if col in df_candidates.columns]
        df_candidates['resume_corpus'] = df_candidates[text_columns].fillna("").astype(str).agg(lambda row: ' '.join(filter(None, row)), axis=1)

if 'cleaned_resume' not in df_candidates.columns:
    df_candidates['cleaned_resume'] = df_candidates['resume_corpus'].apply(clean_text)
else:
    df_candidates['cleaned_resume'] = df_candidates['cleaned_resume'].fillna("").astype(str)

# Pastikan resume_corpus selalu hadir dan aman untuk diproses
if 'resume_corpus' in df_candidates.columns:
    df_candidates['resume_corpus'] = df_candidates['resume_corpus'].fillna("").astype(str)
else:
    df_candidates['resume_corpus'] = df_candidates['cleaned_resume'].fillna("").astype(str)

# ==========================================
# HERO SECTION
# ==========================================
st.markdown("""
    <div style="margin-bottom: 12px;">
        <h1 class="hero-title">HireLens AI Recruitment Screening System</h1>
    </div>
""", unsafe_allow_html=True)

with st.container():
    col_f1, col_f2 = st.columns([3, 1])
    with col_f1:
        selected_role = st.selectbox("Posisi Pekerjaan Target", df_candidates['target_role'].unique())
    with col_f2:
        threshold = st.number_input("Batas Kelulusan Minimal %", min_value=0, max_value=100, value=60)

    default_jd = f"Mencari seorang {selected_role} yang kompeten dengan keterampilan kuat dalam pengembangan perangkat lunak, membangun sistem, pemrograman, dan basis data."

    col_mid1, col_mid2 = st.columns([1, 1])
    with col_mid1:
        target_jd = st.text_area("Deskripsi Pekerjaan", value=default_jd, height=150)
    with col_mid2:
        required_hard_input = st.text_input("Kebutuhan Hard Skills (pisahkan dengan koma)", value="Software Development")
        required_hard = [s.strip().lower() for s in required_hard_input.split(",") if s.strip()]
        required_soft_input = st.text_input("Kebutuhan Soft Skills (pisahkan dengan koma)", value="Critical Thinking")
        required_soft = [s.strip().lower() for s in required_soft_input.split(",") if s.strip()]

    with st.expander("Atur Pembobotan Nilai %", expanded=False):
        st.write("")
        col_wb1, col_wb2, col_wb3, col_wb4 = st.columns(4)
        with col_wb1:
            w_bert = st.slider("Bobot Kesesuaian CV (%)", 0, 100, 55)
        with col_wb2:
            w_exp = st.slider("Bobot Relevansi Pengalaman (%)", 0, 100, 25)
        with col_wb3:
            w_hard = st.slider("Bobot Hard Skill (%)", 0, 100, 15)
        with col_wb4:
            w_soft = st.slider("Bobot Soft Skill (%)", 0, 100, 5)

    # ---------------------------------------------------
    # INTEGRASI FITUR BARU: UPLOAD CV BARU (JSON & PDF)
    # ---------------------------------------------------
    with st.expander("Upload CV", expanded=False):
        uploaded_file = st.file_uploader("Upload candidate CV file:", type=["json", "pdf"])

        @st.cache_resource
        def load_bert():
            return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        bert_model = load_bert()

        if uploaded_file is not None:
            file_key = f"processed_{uploaded_file.name}_{uploaded_file.size}"
            if file_key not in st.session_state:
                new_records = None
                if uploaded_file.name.lower().endswith(".json"):
                    new_records = parse_uploaded_json(uploaded_file)
                elif uploaded_file.name.lower().endswith(".pdf"):
                    new_records = parse_uploaded_pdf(uploaded_file)

                if new_records:
                    success_count = 0
                    for record in new_records:
                        if record['candidate_id'] in st.session_state.df_candidates['candidate_id'].values:
                            continue

                        # Hitung embeddings baru secara instan & dinamis
                        res_text = record['resume_corpus']
                        work_text = record['work_desc_only'] if record['work_desc_only'] else ""

                        res_emb = bert_model.encode([res_text])
                        work_emb = bert_model.encode([work_text])

                        new_row_df = pd.DataFrame([record])
                        new_row_df["ipk"] = pd.to_numeric(new_row_df["ipk"], errors="coerce")
                        new_row_df['creation_date'] = pd.to_datetime(new_row_df['creation_date'])
                        new_row_df['creation_month_year'] = new_row_df['creation_date'].dt.to_period('M').astype(str)

                        # Gabungkan ke basis data session state
                        st.session_state.df_candidates = pd.concat([st.session_state.df_candidates, new_row_df], ignore_index=True)
                        st.session_state.all_res_embs = np.vstack([st.session_state.all_res_embs, res_emb])
                        st.session_state.all_work_embs = np.vstack([st.session_state.all_work_embs, work_emb])

                        success_count += 1

                    if success_count > 0:
                        st.session_state[file_key] = True

                        # Simpan permanen kembali ke disk (.pkl & .npy) agar tetap ada saat reload berikutnya
                        st.session_state.df_candidates.to_pickle("df_candidates_final.pkl")
                        np.save("resume_embeddings.npy", st.session_state.all_res_embs)
                        np.save("work_embeddings.npy", st.session_state.all_work_embs)

                        st.success(f"Berhasil memproses dan menambahkan {success_count} pelamar baru.")
                        st.rerun()
                    else:
                        st.info("Data pelamar ini sudah terdaftar sebelumnya.")

# Normalisasi bobot agar total perhitungan bernilai 100%
total_weight = w_bert + w_hard + w_soft + w_exp
if total_weight > 0:
    w_bert_norm = w_bert / total_weight
    w_hard_norm = w_hard / total_weight
    w_soft_norm = w_soft / total_weight
    w_exp_norm = w_exp / total_weight
else:
    w_bert_norm, w_hard_norm, w_soft_norm, w_exp_norm = 0.45, 0.25, 0.15, 0.15

# Filter data berdasarkan role
df_filtered = df_candidates[df_candidates['target_role'] == selected_role].copy()

# ==========================================
# AI PROCESSING PIPELINE
# ==========================================
if not df_filtered.empty:
    df_filtered['tfidf_score'] = 0.0
    df_filtered['bert_score'] = 0.0
    df_filtered['experience_score'] = 0.0
    df_filtered['Hard Skill Match %'] = 0.0
    df_filtered['Hard Skill Matched'] = "Tidak ada"
    df_filtered['Hard Skill Missing'] = "Tidak ada"
    df_filtered['Soft Skill Match %'] = 0.0
    df_filtered['Soft Skill Matched'] = "Tidak ada"
    df_filtered['Soft Skill Missing'] = "Tidak ada"
    df_filtered['Final Score %'] = 0.0
    df_filtered['Status'] = "Tidak Lolos"

    cleaned_jd = clean_text(target_jd)

    # --- MULTILINGUAL BERT ---
    bert_model = load_bert()
    jd_emb = bert_model.encode([cleaned_jd])

    positional_indices = df_candidates.index.get_indexer(df_filtered.index)

    filtered_res_embs = all_res_embs[positional_indices]
    bert_scores = cosine_similarity(filtered_res_embs, jd_emb).flatten()
    df_filtered['bert_score'] = np.round(bert_scores * 100, 2)

    filtered_work_embs = all_work_embs[positional_indices]
    work_similarity = cosine_similarity(filtered_work_embs, jd_emb).flatten()

    df_filtered['experience_score'] = np.round(work_similarity * 100, 2)
    df_filtered.loc[df_filtered['work_desc_only'] == "", 'experience_score'] = 0.0

    # --- MODEL 3: BREAKDOWN SKILL GAP ANALYSIS ---
    hard_matched_list = []
    hard_missing_list = []
    hard_pct_list = []

    soft_matched_list = []
    soft_missing_list = []
    soft_pct_list = []

    for idx, row in df_filtered.iterrows():
        cand_hard = row['hard_skills_list']
        h_matched, h_missing, h_pct = analyze_skill_gap(cand_hard, required_hard)
        hard_matched_list.append(", ".join(h_matched) if h_matched else "Tidak ada")
        hard_missing_list.append(", ".join(h_missing) if h_missing else "Tidak ada")
        hard_pct_list.append(h_pct)

        cand_soft = row['soft_skills_list']
        s_matched, s_missing, s_pct = analyze_skill_gap(cand_soft, required_soft)
        soft_matched_list.append(", ".join(s_matched) if s_matched else "Tidak ada")
        soft_missing_list.append(", ".join(s_missing) if s_missing else "Tidak ada")
        soft_pct_list.append(s_pct)

    df_filtered['Hard Skill Match %'] = hard_pct_list
    df_filtered['Hard Skill Matched'] = hard_matched_list
    df_filtered['Hard Skill Missing'] = hard_missing_list

    df_filtered['Soft Skill Match %'] = soft_pct_list
    df_filtered['Soft Skill Matched'] = soft_matched_list
    df_filtered['Soft Skill Missing'] = soft_missing_list

    # --- FORMULASI SKOR AKHIR TERBOBOT ---
    df_filtered['Final Score %'] = np.round(
        (df_filtered['bert_score'] * w_bert_norm) +
        (df_filtered['Hard Skill Match %'] * w_hard_norm) +
        (df_filtered['Soft Skill Match %'] * w_soft_norm) +
        (df_filtered['experience_score'] * w_exp_norm),
        2
    )

    df_filtered['Status'] = df_filtered['Final Score %'].apply(lambda x: "Lolos" if x >= threshold else "Tidak Lolos")

    df_ranking = df_filtered.sort_values(by='Final Score %', ascending=False).reset_index(drop=True)

    rename_dict = {
        'name': 'Name',
        'university': 'University',
        'major': 'Major',
        'ipk': 'GPA',
        'experience_score': 'Exp Score %',
        'bert_score': 'CV Match %',
    }
    df_ranking = df_ranking.rename(columns=rename_dict)

    # ===================================================
    # MAIN NAVIGATION (Two-tab Top Layout - Emoji Free)
    # ===================================================
    st.markdown("<div style='margin-bottom: 8px;'></div>", unsafe_allow_html=True)
    tab_screening, tab_analytics = st.tabs([
        "Candidate Screening",
        "Recruitment Analytics"
    ])

    # ---------------------------------------------------
    # TAB 1: CANDIDATE SCREENING (Integrated Master-Detail)
    # ---------------------------------------------------
    with tab_screening:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
                <div class="saas-metric-card">
                    <div class="saas-metric-label">Total Pelamar Terfilter</div>
                    <div class="saas-metric-value">{len(df_ranking)}</div>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            lolos_count = len(df_ranking[df_ranking['Status'] == "Lolos"])
            lolos_pct = np.round(lolos_count/len(df_ranking)*100, 1) if len(df_ranking) > 0 else 0.0
            st.markdown(f"""
                <div class="saas-metric-card">
                    <div class="saas-metric-label">Kandidat Lolos Batas Nilai</div>
                    <div class="saas-metric-value">{lolos_count} <span style="font-size: 14px; font-weight: 500; color: #9CA3AF;">({lolos_pct}%)</span></div>
                </div>
            """, unsafe_allow_html=True)
        with col3:
            avg_score = np.round(df_ranking['Final Score %'].mean(), 1) if not df_ranking.empty else 0.0
            st.markdown(f"""
                <div class="saas-metric-card">
                    <div class="saas-metric-label">Rerata Skor Akhir</div>
                    <div class="saas-metric-value">{avg_score}%</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-bottom: 8px;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Pemeringkatan Kompetensi Kandidat</div>", unsafe_allow_html=True)

        display_cols = [
            'Name', 'University', 'Major', 'GPA',
            'CV Match %', 'Exp Score %',
            'Hard Skill Match %', 'Soft Skill Match %',
            'Final Score %', 'Status'
        ]

        def style_status_col(val):
            if val == "Lolos":
                return 'background-color: rgba(34, 197, 94, 0.12); color: #4ADE80; font-weight: 600; text-align: center; border-radius: 4px;'
            elif val == "Tidak Lolos":
                return 'background-color: rgba(239, 68, 68, 0.12); color: #F87171; font-weight: 600; text-align: center; border-radius: 4px;'
            return ''

        def style_score_col(val):
            return 'color: #60A5FA; font-weight: 700; text-align: center;'

        def style_center_align(val):
            return 'text-align: center;'

        df_display = df_ranking[display_cols].copy()
        df_display.index = df_display.index + 1

        numeric_cols = df_display.select_dtypes(include="number").columns
        format_dict = {col: "{:.2f}" for col in numeric_cols}

        score_cols = ['CV Match %', 'Exp Score %', 'Hard Skill Match %', 'Soft Skill Match %']

        df_styled = (df_display.style
                     .format(format_dict)
                     .applymap(style_status_col, subset=['Status'])
                     .applymap(style_score_col, subset=['Final Score %'])
                     .applymap(style_center_align, subset=score_cols))

        # PEMILIHAN BARIS SECARA NATIVE DARI TABEL RANKING
        event = st.dataframe(
            df_styled,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            key="ranking_table_v2"
        )

        # Cari index terpilih atau default ke baris pertama (0)
        selected_index = 0
        if event and hasattr(event, "selection") and event.selection.rows:
            selected_index = event.selection.rows[0]
        elif "ranking_table_v2" in st.session_state and "selection" in st.session_state.ranking_table_v2:
            rows = st.session_state.ranking_table_v2["selection"].get("rows", [])
            if rows:
                selected_index = rows[0]

        cand_detail = df_ranking.iloc[selected_index]

        # ===================================================
        # SELECTED CANDIDATE SECTION (Terletak Vertikal di Bawah)
        # ===================================================
        st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Kandidat Detail Terpilih</div>", unsafe_allow_html=True)

        status_bg = 'rgba(34, 197, 94, 0.1)' if cand_detail['Status'] == 'Lolos' else 'rgba(239, 68, 68, 0.1)'
        status_color = '#4ADE80' if cand_detail['Status'] == 'Lolos' else '#F87171'
        status_border = 'rgba(34, 197, 94, 0.15)' if cand_detail['Status'] == 'Lolos' else 'rgba(239, 68, 68, 0.15)'

        st.markdown(f"""
            <div class="saas-card" style="margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
                    <div>
                        <h2 style="margin: 0; font-size: 1.35rem; font-weight: 800;">{cand_detail['Name']}</h2>
                        <p style="margin: 4px 0 0 0; color: #9CA3AF; font-size: 0.9rem;">
                            <strong>{cand_detail['University']}</strong> — {cand_detail['Major']} (GPA: {cand_detail['GPA']:.2f})
                        </p>
                    </div>
                    <div style="text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 6px;">
                        <span style="background-color: {status_bg}; color: {status_color}; border: 1px solid {status_border};
                                     padding: 6px 16px; border-radius: 9999px; font-weight: 600; font-size: 0.8rem; letter-spacing: 0.05em; text-transform: uppercase;">
                            {cand_detail['Status']}
                        </span>
                        <div style="font-size: 0.8rem; color: #9CA3AF;">Final Score: <strong style="color: #60A5FA; font-size: 1.1rem;">{cand_detail['Final Score %']:.2f}%</strong></div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        sub_tab_overview, sub_tab_skills, sub_tab_experience, sub_tab_projects = st.tabs([
            "Overview",
            "Skill Gap Analysis",
            "Experience",
            "Projects & Portfolio"
        ])

        # Tab Sub 1: Overview
        with sub_tab_overview:
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.markdown(f"""
                    <div class="saas-metric-card">
                        <div class="saas-metric-label">CV Match</div>
                        <div class="saas-metric-value">{cand_detail['CV Match %']:.2f}%</div>
                    </div>
                """, unsafe_allow_html=True)
            with col_m2:
                st.markdown(f"""
                    <div class="saas-metric-card">
                        <div class="saas-metric-label">Relevansi Pengalaman</div>
                        <div class="saas-metric-value">{cand_detail['Exp Score %']:.2f}%</div>
                    </div>
                """, unsafe_allow_html=True)
            with col_m3:
                st.markdown(f"""
                    <div class="saas-metric-card">
                        <div class="saas-metric-label">Kecocokan Hard Skill</div>
                        <div class="saas-metric-value">{cand_detail['Hard Skill Match %']:.2f}%</div>
                    </div>
                """, unsafe_allow_html=True)
            with col_m4:
                st.markdown(f"""
                    <div class="saas-metric-card">
                        <div class="saas-metric-label">Kecocokan Soft Skill</div>
                        <div class="saas-metric-value">{cand_detail['Soft Skill Match %']:.2f}%</div>
                    </div>
                """, unsafe_allow_html=True)

        # Tab Sub 2: Skill Gap Analysis
        with sub_tab_skills:
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("<div class='section-header'>Analisis Hard Skills</div>", unsafe_allow_html=True)
                st.markdown("<strong>Keahlian yang Dimiliki (Matched):</strong>", unsafe_allow_html=True)
                st.markdown(render_tags(cand_detail['Hard Skill Matched'], "matched"), unsafe_allow_html=True)
                st.markdown("<div style='margin-top:10px;'><strong>Keahlian yang Kurang (Missing):</strong></div>", unsafe_allow_html=True)
                st.markdown(render_tags(cand_detail['Hard Skill Missing'], "missing"), unsafe_allow_html=True)

            with col_s2:
                st.markdown("<div class='section-header'>Analisis Soft Skills</div>", unsafe_allow_html=True)
                st.markdown("<strong>Keahlian yang Dimiliki (Matched):</strong>", unsafe_allow_html=True)
                st.markdown(render_tags(cand_detail['Soft Skill Matched'], "matched"), unsafe_allow_html=True)
                st.markdown("<div style='margin-top:10px;'><strong>Keahlian yang Kurang (Missing):</strong></div>", unsafe_allow_html=True)
                st.markdown(render_tags(cand_detail['Soft Skill Missing'], "missing"), unsafe_allow_html=True)

        # Tab Sub 3: Experience
        with sub_tab_experience:
            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("<div class='section-header'>Pengalaman Organisasi</div>", unsafe_allow_html=True)
                org_html = format_bullet_string(cand_detail.get('organization_name', ''))
                st.markdown(f"<div class='saas-subcard'>{org_html}</div>", unsafe_allow_html=True)

            with col_right:
                st.markdown("<div class='section-header'>Daftar Jabatan Pekerjaan</div>", unsafe_allow_html=True)
                work_name_html = format_bullet_string(cand_detail.get('work_name', ''))
                st.markdown(f"<div class='saas-subcard'>{work_name_html}</div>", unsafe_allow_html=True)

        # Tab Sub 4: Projects & Portfolio
        with sub_tab_projects:
            col_l, col_r = st.columns(2)

            with col_l:
                st.markdown("<div class='section-header'>Riwayat Proyek</div>", unsafe_allow_html=True)
                proj_html = format_bullet_string(cand_detail.get('project_name', ''))
                st.markdown(f"<div class='saas-subcard'>{proj_html}</div>", unsafe_allow_html=True)

            with col_r:
                st.markdown("<div class='section-header'>Prestasi</div>", unsafe_allow_html=True)
                ach_html = format_bullet_string(cand_detail.get('achievement_name', ''))
                st.markdown(f"<div class='saas-subcard'>{ach_html}</div>", unsafe_allow_html=True)

                st.markdown("<div class='section-header'>Tautan Portofolio</div>", unsafe_allow_html=True)
                portfolio_html = format_bullet_string(cand_detail.get('portfolio_link', ''))
                st.markdown(f"<div class='saas-subcard'>{portfolio_html}</div>", unsafe_allow_html=True)

    # ---------------------------------------------------
    # TAB 2: RECRUITMENT ANALYTICS (Purely Charts & Insights)
    # ---------------------------------------------------
    with tab_analytics:
        chart_row1_col1, chart_row1_col2 = st.columns(2)

        with chart_row1_col1:
            fig_hist = px.histogram(
                df_ranking,
                x="Final Score %",
                color="Status",
                title="Distribusi Skor Akhir Kandidat",
                labels={"Final Score %": "Skor Akhir Terbobot (%)"},
                color_discrete_map={
                    "Lolos": "#22C55E",
                    "Tidak Lolos": "#EF4444",
                },
            )
            style_plotly_chart(fig_hist)
            st.plotly_chart(fig_hist, use_container_width=True)

        with chart_row1_col2:
            if "creation_date" in st.session_state.df_candidates.columns:
                trend_data = st.session_state.df_candidates.dropna(subset=["creation_date"]).copy()

                if "creation_month_year" in trend_data.columns:
                    trend_counts = (
                        trend_data["creation_month_year"]
                        .value_counts()
                        .sort_index()
                        .reset_index()
                    )
                    trend_counts.columns = ["Bulan_Tahun", "Jumlah_Kandidat"]

                    if not trend_counts.empty:
                        fig_trend = px.line(
                            trend_counts,
                            x="Bulan_Tahun",
                            y="Jumlah_Kandidat",
                            title="Tren Waktu Masuk Kandidat",
                            markers=True,
                            color_discrete_sequence=["#60A5FA"]
                        )
                        style_plotly_chart(fig_trend)
                        st.plotly_chart(fig_trend, use_container_width=True)
                    else:
                        st.info("Data tren kosong.")
                else:
                    st.info("Kolom 'creation_month_year' tidak ditemukan.")
            else:
                st.info("Kolom 'creation_date' tidak tersedia.")

        st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)
        chart_row2_col1, chart_row2_col2 = st.columns(2)

        with chart_row2_col1:
            all_hard_skills = []
            if "hard_skills_list" in df_ranking.columns:
                for sublist in df_ranking["hard_skills_list"]:
                    if isinstance(sublist, list):
                        all_hard_skills.extend(sublist)
                    elif isinstance(sublist, str):
                        try:
                            parsed = ast.literal_eval(sublist)
                            if isinstance(parsed, list):
                                all_hard_skills.extend(parsed)
                        except:
                            pass

            if all_hard_skills:
                df_skills = (
                    pd.DataFrame(all_hard_skills, columns=["Skill"])
                    .value_counts()
                    .reset_index(name="Jumlah")
                )
                fig_bar_hard = px.bar(
                    df_skills.head(10),
                    x="Jumlah",
                    y="Skill",
                    title="Top 10 Hard Skill Pelamar",
                    orientation="h",
                    color="Jumlah",
                    color_continuous_scale=["#1E3A8A", "#60A5FA"],
                )
                fig_bar_hard.update_layout(yaxis={"categoryorder": "total ascending"})
                style_plotly_chart(fig_bar_hard)
                fig_bar_hard.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_bar_hard, use_container_width=True)
            else:
                st.info("Tidak ada data hard skill terdeteksi.")

        with chart_row2_col2:
            all_soft_skills = []
            if "soft_skills_list" in df_ranking.columns:
                for sublist in df_ranking["soft_skills_list"]:
                    if isinstance(sublist, list):
                        all_soft_skills.extend(sublist)
                    elif isinstance(sublist, str):
                        try:
                            parsed = ast.literal_eval(sublist)
                            if isinstance(parsed, list):
                                all_soft_skills.extend(parsed)
                        except:
                            pass

            if all_soft_skills:
                df_skills_soft = (
                    pd.DataFrame(all_soft_skills, columns=["Skill"])
                    .value_counts()
                    .reset_index(name="Jumlah")
                )
                fig_bar_soft = px.bar(
                    df_skills_soft.head(10),
                    x="Jumlah",
                    y="Skill",
                    title="Top 10 Soft Skill Pelamar",
                    orientation="h",
                    color="Jumlah",
                    color_continuous_scale=["#5B21B6", "#A78BFA"],
                )
                fig_bar_soft.update_layout(yaxis={"categoryorder": "total ascending"})
                style_plotly_chart(fig_bar_soft)
                fig_bar_soft.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_bar_soft, use_container_width=True)
            else:
                st.info("Tidak ada data soft skill terdeteksi.")

        st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)
        chart_row3_col1, chart_row3_col2 = st.columns(2)

        with chart_row3_col1:
            role_counts = (
                st.session_state.df_candidates["target_role"]
                .value_counts()
                .reset_index()
            )
            role_counts.columns = ["Posisi", "Jumlah Pelamar"]

            fig_role_counts = px.bar(
                role_counts.head(10),
                x="Jumlah Pelamar",
                y="Posisi",
                title="Top 10 Posisi dengan Jumlah Pelamar Terbanyak",
                orientation="h",
                color="Jumlah Pelamar",
                color_continuous_scale=["#065F46", "#34D399"],
            )
            fig_role_counts.update_layout(yaxis={"categoryorder": "total ascending"})
            style_plotly_chart(fig_role_counts)
            fig_role_counts.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_role_counts, use_container_width=True)

        with chart_row3_col2:
            st.session_state.df_candidates["ipk"] = pd.to_numeric(st.session_state.df_candidates["ipk"], errors="coerce")
            st.session_state.df_candidates.loc[
                (st.session_state.df_candidates["ipk"] < 0) | (st.session_state.df_candidates["ipk"] > 4),
                "ipk"
            ] = np.nan

            role_ipk = (
                st.session_state.df_candidates
                .groupby("target_role")["ipk"]
                .mean()
                .reset_index()
            )
            role_ipk.columns = ["Posisi", "Rata-rata IPK"]
            role_ipk = role_ipk.sort_values(
                by="Rata-rata IPK",
                ascending=False,
            )

            fig_role_ipk = px.bar(
                role_ipk.head(10),
                x="Rata-rata IPK",
                y="Posisi",
                title="Top 10 Posisi dengan Rata-rata IPK Tertinggi",
                orientation="h",
                color="Rata-rata IPK",
                color_continuous_scale=["#115E59", "#2DD4BF"],
            )
            fig_role_ipk.update_layout(yaxis={"categoryorder": "total ascending"})
            style_plotly_chart(fig_role_ipk)
            fig_role_ipk.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_role_ipk, use_container_width=True)

