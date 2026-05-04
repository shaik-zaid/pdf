import streamlit as st
import os
import re
from typing import List, Tuple, Dict
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# SIMPLE PAGE SETUP

st.set_page_config(page_title="AI Resume Analyzer", layout="wide")


# HELPER FUNCTIONS


def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF using PyPDFLoader"""
    try:
        # Save file temporarily
        temp_path = "temp.pdf"
        with open(temp_path, "wb") as f:
            f.write(pdf_file.getbuffer())
        
        # Extract text
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        text = "\n".join([doc.page_content for doc in docs])
        
        # Clean up
        os.remove(temp_path)
        return text
    except Exception as e:
        st.error(f"Error: {e}")
        return ""


def extract_skills(text: str) -> List[str]:
    """Extract skills from text using keyword matching"""
    skills_list = {
        'python', 'javascript', 'java', 'react', 'django', 'flask', 'node.js',
        'sql', 'mongodb', 'postgresql', 'aws', 'azure', 'docker', 'kubernetes',
        'git', 'html', 'css', 'typescript', 'angular', 'vue', 'spring',
        'machine learning', 'tensorflow', 'pandas', 'numpy', 'leadership',
        'communication', 'teamwork', 'agile', 'c++', 'go', 'rust', 'php',
        'jenkins', 'ci/cd', 'linux', 'bash', 'redis', 'elasticsearch'
    }
    
    text_lower = text.lower()
    found = []
    
    for skill in skills_list:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    
    return sorted(list(set(found)))


def calculate_match(resume_skills: List[str], job_skills: List[str]) -> Tuple[float, List[str]]:
    """Calculate match percentage and missing skills"""
    if not job_skills:
        return 0.0, []
    
    resume_set = set(s.lower() for s in resume_skills)
    job_set = set(s.lower() for s in job_skills)
    
    matched = resume_set.intersection(job_set)
    percentage = (len(matched) / len(job_set)) * 100
    missing = list(job_set - resume_set)
    
    return round(percentage, 1), missing


def get_groq_analysis(resume_text: str, job_desc: str, missing: List[str]) -> Dict[str, str]:
    """Get analysis from Groq LLM"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {
            'analysis': 'Error: No API key. Set GROQ_API_KEY in .env',
            'improvements': 'Error',
            'bullet_points': 'Error',
            'ats_tips': 'Error'
        }
    
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7, api_key=api_key)
    
    try:
        # Prompt 1: Analysis
        p1 = f"Analyze this resume against job description (max 150 words).\nResume:\n{resume_text[:1000]}\n\nJob:\n{job_desc[:1000]}"
        r1 = llm.invoke(p1).content
        
        # Prompt 2: Improvements
        p2 = f"Give 5 improvements for this resume to match job. Missing skills: {', '.join(missing[:5])}.\n\nResume:\n{resume_text[:800]}\n\nJob:\n{job_desc[:800]}"
        r2 = llm.invoke(p2).content
        
        # Prompt 3: Bullet Points
        p3 = f"Rewrite 3 resume bullet points for this job (make them impact-focused):\n{job_desc[:500]}"
        r3 = llm.invoke(p3).content
        
        # Prompt 4: ATS Tips
        p4 = f"Give 5 ATS optimization tips for this resume and job:\n{resume_text[:400]}\n{job_desc[:400]}"
        r4 = llm.invoke(p4).content
        
        return {
            'analysis': r1,
            'improvements': r2,
            'bullet_points': r3,
            'ats_tips': r4
        }
    except Exception as e:
        return {
            'analysis': f'Error: {str(e)}',
            'improvements': 'Error',
            'bullet_points': 'Error',
            'ats_tips': 'Error'
        }

# MAIN APP


st.title(" AI Resume Analyzer")
st.write("Upload your resume and paste a job description to get AI-powered analysis")
st.divider()

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("1️Upload Resume (PDF)")
    pdf_file = st.file_uploader("Choose PDF", type=['pdf'])

with col2:
    st.subheader("2️ Paste Job Description")
    job_description = st.text_area("Job Description", height=200, placeholder="Paste job description here...")

# Analyze button
if st.button("ANALYZE", type="primary", use_container_width=True):
    if pdf_file is None:
        st.error(" Upload a resume first")
        st.stop()
    
    if not job_description.strip():
        st.error(" Paste a job description first")
        st.stop()
    
    # Process
    with st.spinner(" Analyzing..."):
        # Extract resume text
        resume_text = extract_text_from_pdf(pdf_file)
        if not resume_text:
            st.error("Could not read PDF")
            st.stop()
        
        # Extract skills
        resume_skills = extract_skills(resume_text)
        job_skills = extract_skills(job_description)
        
        # Calculate match
        match_percent, missing_skills = calculate_match(resume_skills, job_skills)
        
        # Get LLM analysis
        results = get_groq_analysis(resume_text, job_description, missing_skills)
    
    # Display results
    st.success("Analysis Complete!")
    st.divider()
    
    # Score
    st.markdown(f'<div class="score-box"><div class="score-text">{match_percent}%</div><div>Job Match Score</div></div>', unsafe_allow_html=True)
    st.divider()
    
    # Skills
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Your Skills")
        if resume_skills:
            skills_html = "".join([f'<span class="skill-tag">{s}</span>' for s in resume_skills[:12]])
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.info("No skills found")
    
    with col2:
        st.subheader(" Missing Skills")
        if missing_skills:
            missing_html = "".join([f'<span class="missing-tag">{s}</span>' for s in missing_skills[:12]])
            st.markdown(missing_html, unsafe_allow_html=True)
        else:
            st.success("All skills covered!")
    
    st.divider()
    
    # Analysis results
    st.subheader(" Analysis")
    st.info(results['analysis'])
    
    st.subheader(" Improvements (5 Tips)")
    st.warning(results['improvements'])
    
    st.subheader(" Better Bullet Points")
    st.success(results['bullet_points'])
    
    st.subheader("ATS Tips")
    st.info(results['ats_tips'])