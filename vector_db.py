import streamlit as st
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from io import BytesIO
from google.genai.errors import APIError

# --- NEW IMPORTS for Vector DB ---
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
# -----------------------------------


# --- 1. Configuration & Client Setup ---

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found. Please set your GOOGLE_API_KEY in the .env file.")
    st.stop()

client = genai.Client()
MODEL_NAME = "gemini-2.5-flash" 

# --- NEW: Embedding Model Setup (Run once for performance) ---
@st.cache_resource
def load_embedding_model():
    """Loads a pre-trained sentence transformer model for skill embedding."""
    # Using a small, fast model for demonstration
    return SentenceTransformer('all-MiniLM-L6-v2')

try:
    EMBEDDING_MODEL = load_embedding_model()
    EMBEDDING_DIM = EMBEDDING_MODEL.get_sentence_embedding_dimension()
except Exception as e:
    st.error(f"❌ Failed to load embedding model. Please check FAISS/sentence-transformers installation. Error: {e}")
    st.stop()
# -------------------------------------------------------------

# --- 2. Prompts and Schema (Minimal Required) ---

INTERVIEW_GENERATION_PROMPT = """
You are a Resume Skill Extractor. Your sole task is to analyze the provided resume content (file or link).

1.  **Extract Skills:** Identify ONLY technical skills (programming languages, tools, frameworks, cloud, DevOps, ML, data analysis, etc.).
2.  **Strict Output Format:** You MUST return the result as a single JSON object containing only the extracted skills. DO NOT include any interview questions or conversational text.
"""

# Defining the schema to ONLY include skills_extracted
INTERVIEW_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "skills_extracted": {"type": "array", "items": {"type": "string"}, "description": "List of only technical skills."}
    },
    "required": ["skills_extracted"]
}


# --- 3. Gemini Core Functions (File/URL Processing - Unchanged) ---

def get_structured_response(contents):
    """Generates structured JSON content containing only extracted skills."""
    contents.insert(0, INTERVIEW_GENERATION_PROMPT)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=INTERVIEW_RESPONSE_SCHEMA
            )
        )
        return json.loads(response.text)
    except Exception as e:
        st.error(f"⚠️ Gemini API Error during extraction: {e}")
        return None

def process_uploaded_file(uploaded_file):
    """Uploads file to Gemini and requests skill extraction."""
    file_bytes = uploaded_file.getvalue()
    file_stream = BytesIO(file_bytes)
    
    uploaded_file_ref = None
    
    try:
        uploaded_file_ref = client.files.upload(
            file=file_stream, 
            config={
                'mime_type': uploaded_file.type,
                'display_name': uploaded_file.name 
            } 
        )
        
        return get_structured_response([uploaded_file_ref])

    except Exception as e:
        st.error(f"⚠️ Error processing file: {e}")
        return None
        
    finally:
        # Crucial: Clean up the uploaded file from the Gemini server
        if uploaded_file_ref:
            try:
                client.files.delete(name=uploaded_file_ref.name)
            except Exception:
                pass

def process_url_content(url):
    """Requests skill extraction from a given URL."""
    prompt_for_url = f"Analyze the public content at this URL (GitHub/LinkedIn/Portfolio) and extract the required data. URL: {url}"
    return get_structured_response([prompt_for_url])

# --- NEW: Vector DB Logic and Display ---

def display_skills_graph_faiss(skills_list):
    """
    Converts skills to vectors, builds a FAISS index, and allows querying 
    to demonstrate the Vector DB concept.
    """
    st.subheader("📊 Skills Graph Visualization (Vector DB Concept)")
    
    # 1. Generate Embeddings (Vectors)
    st.info(f"Generating vectors for {len(skills_list)} extracted skills...")
    try:
        skill_vectors = EMBEDDING_MODEL.encode(skills_list, convert_to_numpy=True)
    except Exception as e:
        st.error(f"Embedding failed: {e}")
        return

    # 2. Build FAISS Index (Vector DB)
    index = faiss.IndexFlatL2(EMBEDDING_DIM) # L2 (Euclidean distance) index
    index.add(skill_vectors)
    st.success(f"FAISS Vector DB built and loaded with {index.ntotal} skill vectors (Dimension: {EMBEDDING_DIM}).")

    st.markdown("---")
    st.subheader("Find Related Skills (Semantic Search)")

    # User input for querying related skills
    search_query = st.text_input(
        "Search for a related skill (e.g., 'cloud infrastructure'):",
        key="faiss_search_query",
        value=skills_list[0] if skills_list else "Python programming"
    )
    
    if st.button("Find Closest Skills"):
        if not search_query:
            st.warning("Please enter a query skill.")
            return

        with st.spinner(f"Searching Vector DB for skills related to '{search_query}'..."):
            
            # 3. Query the Index
            # Convert the query text into a vector using the same model
            query_vector = EMBEDDING_MODEL.encode([search_query], convert_to_numpy=True)
            
            # Search the index for the 5 nearest neighbors (K=5)
            k = min(5, index.ntotal)
            distances, indices = index.search(query_vector, k)
            
            # 4. Display Results
            results_df = pd.DataFrame({
                'Skill': [skills_list[i] for i in indices[0]],
                'Distance (L2)': [f"{d:.4f}" for d in distances[0]]
            })
            
            st.success("Closest Skills Found:")
            st.table(results_df)
            
            st.markdown("""
            *Interpretation:* Skills with a **lower Distance (L2)** are semantically
            closer to your query in the Vector DB space, demonstrating the 
            **Skills Graph concept** by finding related capabilities.
            """)


# --- 4. Streamlit UI and Logic (Modified) ---

st.title("📄 Resume Skill Extractor")
st.caption("Powered by Gemini for technical skill identification.")

# --- Session State Management for UI ---
if 'extraction_state' not in st.session_state:
    st.session_state.extraction_state = 'INPUT'
if 'extracted_skills' not in st.session_state:
    st.session_state.extracted_skills = None

# --- UI for Input ---
if st.session_state.extraction_state == 'INPUT':
    
    st.subheader("Initial Setup: Upload Resume or Link")
    
    input_type = st.radio(
        "Choose Resume Input Type:",
        ("Upload Resume File", "Provide Public Link (GitHub/LinkedIn/Portfolio)"),
        key="input_type_radio"
    )

    file_upload = None
    link_input = None
    
    if input_type == "Upload Resume File":
        file_upload = st.file_uploader(
            "Upload Your Resume File (PDF, DOCX, Image)", 
            type=["pdf", "docx", "png", "jpg", "jpeg"], 
            accept_multiple_files=False,
            key="file_upload_input"
        )
    else:
        link_input = st.text_input(
            "Paste Public Link:",
            key="link_input_text",
            placeholder="https://github.com/username/repo or portfolio URL"
        )

    if st.button("Extract Skills"):
        
        is_file_ready = (input_type == "Upload Resume File" and file_upload is not None)
        is_link_ready = (input_type == "Provide Public Link (GitHub/LinkedIn/Portfolio)" and link_input and link_input.strip() != "")
        
        if is_file_ready or is_link_ready:
            st.session_state.input_type = input_type
            st.session_state.file_upload_obj = file_upload
            st.session_state.link_input_str = link_input
            st.session_state.extraction_state = 'EXTRACTING'
            st.rerun()
            
        else:
            st.warning("⚠️ Please provide a valid input to start the extraction.")

# --- UI for Extraction Process ---
elif st.session_state.extraction_state == 'EXTRACTING':
    st.subheader("Processing...")
    
    extracted_data = None
    
    if st.session_state.input_type == "Upload Resume File":
        with st.spinner("Analyzing uploaded file and extracting skills..."):
            extracted_data = process_uploaded_file(st.session_state.file_upload_obj)
            
    elif st.session_state.input_type == "Provide Public Link (GitHub/LinkedIn/Portfolio)":
        with st.spinner(f"Analyzing content at {st.session_state.link_input_str} and extracting skills..."):
            extracted_data = process_url_content(st.session_state.link_input_str)
            
    if extracted_data:
        st.session_state.extracted_skills = extracted_data.get('skills_extracted', [])
        st.session_state.extraction_state = 'RESULT'
    else:
        st.session_state.extraction_state = 'INPUT'
    st.rerun()


# --- UI for Results ---
elif st.session_state.extraction_state == 'RESULT':
    
    st.success("✅ Technical Skills Extracted!")
    
    if st.session_state.extracted_skills:
        # --- Display Extracted Skills ---
        st.subheader("Extracted Skills")
        
        skills_list = st.session_state.extracted_skills
        cols = st.columns(5)
        for i, skill in enumerate(skills_list):
            with cols[i % 5]:
                st.markdown(f"**`{skill}`**")
        st.markdown("---")

        # --- Display FAISS Vector DB/Skills Graph ---
        display_skills_graph_faiss(skills_list)
        
    else:
        st.warning("No technical skills were extracted from the provided source.")
        
    st.markdown("---")
        
    if st.button("Start New Extraction"):
        st.session_state.extracted_skills = None
        st.session_state.extraction_state = 'INPUT'
        st.rerun()