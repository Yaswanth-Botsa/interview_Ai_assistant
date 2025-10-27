import streamlit as st
import os
import json
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from io import BytesIO
from google.genai.errors import APIError
from streamlit_mic_recorder import speech_to_text 

# --- 1. Configuration & State Initialization ---

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 

# --- Session State Initialization ---
if 'interview_state' not in st.session_state:
    st.session_state.interview_state = 'UPLOAD'
if 'json_data' not in st.session_state:
    st.session_state.json_data = None
if 'conceptual_q_index' not in st.session_state:
    st.session_state.conceptual_q_index = 0
if 'interview_history' not in st.session_state:
    st.session_state.interview_history = []
if 'conceptual_q_list' not in st.session_state:
    st.session_state.conceptual_q_list = []
if 'coding_answers' not in st.session_state:
    st.session_state.coding_answers = {'easy': '', 'medium': '', 'sql_basic': ''}
if 'coding_submissions' not in st.session_state:
    st.session_state.coding_submissions = {'easy': False, 'medium': False, 'sql_basic': False}
if 'last_stt_result' not in st.session_state:
    st.session_state.last_stt_result = None
if 'global_coding_language' not in st.session_state:
    st.session_state.global_coding_language = 'Python'
if 'speech_language' not in st.session_state:
    st.session_state.speech_language = 'en' 
if 'scores' not in st.session_state:
    # Store aggregated scores
    st.session_state.scores = {'conceptual': {'total_score': 0, 'count': 0},
                               'coding': {'total_score': 0, 'count': 0}}


# Check for API Key
if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found. Please ensure it's in your .env file.")
    st.stop()

# Configure the Gemini Client
client = genai.Client()
MODEL_NAME = "gemini-2.5-flash" 

# --- 2. Prompts and Schema ---

INTERVIEW_GENERATION_PROMPT = """
You are an AI Technical Interview Assistant. Your task is to analyze the provided resume content (file or link) and generate a complete, structured interview plan based on the candidate's extracted technical skills.
... (rest of the prompt is assumed here)
"""

INTERVIEW_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "skills_extracted": {"type": "array", "items": {"type": "string"}, "description": "List of only technical skills."},
        "conceptual_questions": {
            "type": "object",
            "properties": {
                "easy": {"type": "array", "items": {"type": "string"}, "description": "2 easy conceptual questions."},
                "medium": {"type": "array", "items": {"type": "string"}, "description": "2 medium conceptual questions."},
                "hard": {"type": "string", "description": "1 hard conceptual question."}
            },
            "required": ["easy", "medium", "hard"]
        },
        "coding_questions": {
            "type": "object",
            "properties": {
                "easy": {"type": "string", "description": "1 easy coding question."},
                "medium": {"type": "string", "description": "1 medium coding question."},
                "sql_basic": {"type": "string", "description": "1 basic SQL question."}
            },
            "required": ["easy", "medium", "sql_basic"]
        },
        "workflow_instructions": {"type": "string", "description": "Instructions regarding question flow and input type."}
    },
    "required": ["skills_extracted", "conceptual_questions", "coding_questions", "workflow_instructions"]
}

# --- SCORING PROMPT & SCHEMA ---

CONCEPTUAL_SCORING_PROMPT = """
You are an expert technical evaluator. You MUST analyze the candidate's answer for the provided question and score it based on the following 10-point rubric. 
The score MUST be returned strictly as a JSON object, DO NOT include any other text.

Question: {question}
Candidate Answer: {answer}

Scoring Rubric (10 points total):
1. Concept Understanding (Max 4 points): Accuracy and depth of technical explanation.
2. Use of Example (Max 3 points): Relevance, clarity, and effectiveness of examples or analogies.
3. Clarity and Structure (Max 3 points): Organization, conciseness, and professionalism of the answer.

Return a JSON object with the score breakdown and the total score.
"""

CONCEPTUAL_SCORING_SCHEMA = {
    "type": "object",
    "properties": {
        "concept_understanding": {"type": "number", "description": "Score out of 4 for concept understanding."},
        "use_of_example": {"type": "number", "description": "Score out of 3 for use of example."},
        "clarity_and_structure": {"type": "number", "description": "Score out of 3 for clarity and structure."},
        "total_score": {"type": "number", "description": "Total score out of 10."}
    },
    "required": ["concept_understanding", "use_of_example", "clarity_and_structure", "total_score"]
}

CODING_SCORING_PROMPT = """
You are an expert technical evaluator. You MUST analyze the candidate's code submission for the provided question and score it based on the following 10-point rubric. 
The score MUST be returned strictly as a JSON object, DO NOT include any other text.

Question: {question}
Candidate Code: {code}

Scoring Rubric (10 points total):
1. Logic and Approach (Max 5 points): Correctness, efficiency of the algorithm, and problem-solving method.
2. Time and Space Complexity (Max 3 points): Implicit or explicit discussion/demonstration of optimal complexity.
3. Syntax Accuracy (Max 2 points): Correct use of the programming language syntax and style.

Return a JSON object with the score breakdown and the total score.
"""

CODING_SCORING_SCHEMA = {
    "type": "object",
    "properties": {
        "logic_and_approach": {"type": "number", "description": "Score out of 5 for logic and approach."},
        "complexity": {"type": "number", "description": "Score out of 3 for time and space complexity."},
        "syntax_accuracy": {"type": "number", "description": "Score out of 2 for syntax accuracy."},
        "total_score": {"type": "number", "description": "Total score out of 10."}
    },
    "required": ["logic_and_approach", "complexity", "syntax_accuracy", "total_score"]
}


# --- 3. Gemini Core Functions (Modified for Scoring) ---

def get_gemini_response_structured(contents, prompt, schema):
    """Generates structured JSON content from Gemini."""
    contents.insert(0, prompt)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema
            )
        )
        return json.loads(response.text)
    except Exception as e:
        st.error(f"⚠️ Structured API Error: {e}")
        return None

def evaluate_answer(question, answer, skills):
    """Generates a brief evaluation of the candidate's answer."""
    evaluation_prompt = f"""
    You are an expert technical interviewer.
    EVALUATE the candidate's answer based on the question asked and their alleged skills: {', '.join(skills)}.
    Question: {question}
    Candidate Answer (from speech-to-text): {answer}

    Provide a brief, professional evaluation (2-3 sentences max). Do not ask the next question.
    """
    # Use the unstructured content generation function for the evaluation text
    return client.models.generate_content(
        model=MODEL_NAME,
        contents=[evaluation_prompt],
    ).text


def score_conceptual_answer(question, answer):
    """Generates a structured score for a conceptual answer."""
    prompt = CONCEPTUAL_SCORING_PROMPT.format(question=question, answer=answer)
    return get_gemini_response_structured(
        contents=[],
        prompt=prompt,
        schema=CONCEPTUAL_SCORING_SCHEMA
    )

def score_coding_answer(question, code):
    """Generates a structured score for a coding answer."""
    prompt = CODING_SCORING_PROMPT.format(question=question, code=code)
    return get_gemini_response_structured(
        contents=[],
        prompt=prompt,
        schema=CODING_SCORING_SCHEMA
    )

def process_uploaded_file(uploaded_file):
    # ... (function body remains the same as before the scoring update)
    file_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type
    file_stream = BytesIO(file_bytes)
    
    uploaded_file_ref = None
    
    try:
        uploaded_file_ref = client.files.upload(
            file=file_stream, 
            config={
                'mime_type': mime_type,
                'display_name': uploaded_file.name 
            } 
        )
        
        json_response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[INTERVIEW_GENERATION_PROMPT, uploaded_file_ref],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=INTERVIEW_RESPONSE_SCHEMA
            )
        ).text
        
        return json_response

    except Exception as e:
        st.error(f"⚠️ An error occurred during file processing or API call. Error: {e}")
        return None
        
    finally:
        if uploaded_file_ref:
            try:
                client.files.delete(name=uploaded_file_ref.name)
            except Exception:
                pass

def process_url_content(url):
    # ... (function body remains the same as before the scoring update)
    prompt_for_url = f"Analyze the public content at this URL (GitHub/LinkedIn) and extract the required data. URL: {url}"

    json_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[INTERVIEW_GENERATION_PROMPT, prompt_for_url],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=INTERVIEW_RESPONSE_SCHEMA
        )
    ).text
    return json_response


# --- 4. Streamlit Interview Flow Logic (Updated) ---

def start_interview_flow(json_data):
    """Prepares the state for the conceptual interview loop."""
    try:
        data = json.loads(json_data)
        
        conceptual_qs = data['conceptual_questions']
        q_list = (
            conceptual_qs['easy'] + 
            conceptual_qs['medium'] + 
            [conceptual_qs['hard']]
        )
        
        st.session_state.json_data = data
        st.session_state.conceptual_q_list = q_list
        st.session_state.conceptual_q_index = 0
        st.session_state.interview_state = 'INTERVIEWING'
        st.session_state.interview_history = []
        st.session_state.coding_answers = {'easy': {'code': '', 'score': None, 'submission': False}, 
                                           'medium': {'code': '', 'score': None, 'submission': False}, 
                                           'sql_basic': {'code': '', 'score': None, 'submission': False}}
        st.session_state.coding_submissions = {'easy': False, 'medium': False, 'sql_basic': False}
        st.session_state.last_stt_result = None
        st.session_state.scores = {'conceptual': {'total_score': 0, 'count': 0},
                                   'coding': {'total_score': 0, 'count': 0}}
        st.rerun()

    except json.JSONDecodeError:
        st.error("Failed to parse the JSON response from Gemini. Please try again.")

def handle_conceptual_answer(stt_result):
    """Handles the user's speech-to-text answer submission, scores it, and moves to the next question."""
    
    current_question = st.session_state.conceptual_q_list[st.session_state.conceptual_q_index]
    
    if not stt_result or not stt_result.strip():
        st.error("❌ No voice input captured or recognized. Please try recording again.")
        return
    
    with st.spinner("Processing speech, performing AI evaluation and scoring..."):
        # 1. Get descriptive evaluation
        evaluation_text = evaluate_answer(current_question, stt_result, st.session_state.json_data['skills_extracted'])
        
        # 2. Get structured score
        score_data = score_conceptual_answer(current_question, stt_result)
    
    if score_data and score_data.get('total_score') is not None:
        # Update aggregate conceptual score
        st.session_state.scores['conceptual']['total_score'] += score_data['total_score']
        st.session_state.scores['conceptual']['count'] += 1

    # Store the exchange in history
    st.session_state.interview_history.append({
        'question': current_question,
        'answer': stt_result, 
        'evaluation': evaluation_text,
        'score_data': score_data # Store the detailed score object
    })
    
    st.session_state.last_stt_result = stt_result
    st.session_state.conceptual_q_index += 1
    
    if st.session_state.conceptual_q_index >= len(st.session_state.conceptual_q_list):
        st.session_state.interview_state = 'CODING'
    
    st.rerun()

def render_conceptual_interview():
    """Renders the current question and the mic recorder input."""
    
    st.header("🎤 Conceptual Interview Phase")
    
    # Display History
    if st.session_state.interview_history:
        st.subheader("Interview History (Conceptual)")
        with st.expander("Show/Hide History"):
            for item in st.session_state.interview_history:
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(f"🗣️ **Candidate Answer:** *{item['answer']}*") 
                st.success(f"**AI Evaluation:** {item['evaluation']}")
                
                score = item.get('score_data')
                if score and score.get('total_score') is not None:
                     st.info(f"**Score:** {score['total_score']}/10 (Concept: {score['concept_understanding']}/4, Example: {score['use_of_example']}/3, Clarity: {score['clarity_and_structure']}/3)")
                else:
                    st.warning("Scoring failed for this question.")
                st.markdown("---")

    # Display Current Question
    q_index = st.session_state.conceptual_q_index
    q_text = st.session_state.conceptual_q_list[q_index]
    
    st.subheader(f"Current Question {q_index + 1}/{len(st.session_state.conceptual_q_list)}:")
    st.info(f"**AI Interviewer:** {q_text}")
    
    st.markdown("---")

    # --- Language Selection for Speech (same as before) ---
    st.markdown("🌐 **Speech Settings:** Select the language you will speak.")
    
    language_options = {
        "en": "English", "hi": "Hindi", "kn": "Kannada", "ta": "Tamil",
        "te": "Telugu", "ml": "Malayalam", "mr": "Marathi"
    }
    
    selected_language_code = st.selectbox(
        "Select Speech Language:",
        options=list(language_options.keys()),
        format_func=lambda x: language_options[x],
        index=list(language_options.keys()).index(st.session_state.speech_language) if st.session_state.speech_language in language_options else 0,
        key='speech_language_selector'
    )
    st.session_state.speech_language = selected_language_code

    st.markdown("📢 **Speak your answer into the microphone below.** When you stop recording, your speech will be converted to text and submitted automatically for evaluation.")
    
    # --- MICROPHONE/STT INTEGRATION ---
    stt_result = speech_to_text(
        language=st.session_state.speech_language,
        just_once=True,
        use_container_width=True,
        key=f"stt_input_{q_index}" 
    )

    if stt_result:
        if stt_result.strip() and stt_result != st.session_state.last_stt_result:
            st.success(f"📝 **Captured Text ({language_options[st.session_state.speech_language]}):** {stt_result}")
            handle_conceptual_answer(stt_result)


def handle_code_submission(question_key, code, question_text):
    """Handles submission for a specific coding question, scores it, and updates state."""
    
    code_exists = code.strip()
    
    if code_exists:
        with st.spinner(f"Scoring code for {question_key.replace('_', ' ').title()}..."):
            score_data = score_coding_answer(question_text, code)
    else:
        score_data = None
        st.warning(f"⚠️ No code provided for **{question_key.replace('_', ' ').title()}**. Score set to 0/10.")

    # 1. Update the code and submission status
    st.session_state.coding_answers[question_key]['code'] = code
    st.session_state.coding_answers[question_key]['submission'] = True
    st.session_state.coding_submissions[question_key] = True

    # 2. Update the score structure
    if score_data and score_data.get('total_score') is not None:
        st.session_state.coding_answers[question_key]['score'] = score_data
        
        # 3. Update aggregate coding score
        st.session_state.scores['coding']['total_score'] += score_data['total_score']
        st.session_state.scores['coding']['count'] += 1
        st.success(f"✅ Code for **{question_key.replace('_', ' ').title()}** submitted and scored: **{score_data['total_score']}/10**.")
    elif not code_exists:
         # If no code submitted, manually set score to 0/10
        st.session_state.coding_answers[question_key]['score'] = {'total_score': 0, 'logic_and_approach': 0, 'complexity': 0, 'syntax_accuracy': 0}
        st.success(f"✅ Submission recorded for **{question_key.replace('_', ' ').title()}**.")
    else:
        # Scoring failed for non-empty code
        st.session_state.coding_answers[question_key]['score'] = None
        st.error(f"❌ Scoring failed for **{question_key.replace('_', ' ').title()}**. Please try again or submit an empty answer.")

def render_coding_interview():
    """Renders the coding questions and dedicated editors."""
    st.header("💻 Coding Interview Phase")
    
    st.markdown("**Instructions:** You can attempt these problems in any order. Your solution is stored after you click Submit.")
    st.markdown("---")

    coding_qs = st.session_state.json_data['coding_questions']
    
    # Define options and calculate the index based on the stored value
    language_options = ('Python', 'Java', 'C++', 'C')
    
    try:
        default_index = language_options.index(st.session_state.global_coding_language)
    except ValueError:
        default_index = 0
        st.session_state.global_coding_language = 'Python'
    
    # Selectbox instantiation
    language = st.selectbox(
        "Select Programming Language for Coding (Q1 & Q2):",
        options=language_options,
        index=default_index,
        key='global_coding_language'
    )
    
    # --- Helper to display submission status and score ---
    def display_code_status(q_key):
        data = st.session_state.coding_answers[q_key]
        if data['submission']:
            score = data['score']['total_score'] if data['score'] else 'N/A'
            st.success(f"Status: Submitted | Score: **{score}/10**")
            if data['score']:
                score_data = data['score']
                st.markdown(f"**Breakdown:** Logic: {score_data['logic_and_approach']}/5, Complexity: {score_data['complexity']}/3, Syntax: {score_data['syntax_accuracy']}/2")
        else:
            st.info("Status: Pending Submission")

    # --- Coding Question 1: EASY ---
    q_key = 'easy'
    q_text = coding_qs[q_key]
    st.subheader(f"1. Easy Coding Question (Language: {language})")
    st.code(q_text)
    
    display_code_status(q_key)
    
    editor_key = f'coding_editor_{q_key}'
    code = st.text_area("Your Solution:", height=200, key=editor_key, value=st.session_state.coding_answers[q_key]['code'])
    
    if st.button(f"Submit Code: Easy Q1", key=f"submit_{q_key}"):
        handle_code_submission(q_key, code, q_text)
        st.rerun() # Rerun to update status display
        
    st.markdown("---")
    
    # --- Coding Question 2: MEDIUM ---
    q_key = 'medium'
    q_text = coding_qs[q_key]
    st.subheader(f"2. Medium Coding Question (Language: {language})")
    st.code(q_text)
    
    display_code_status(q_key)
    
    editor_key = f'coding_editor_{q_key}'
    code = st.text_area("Your Solution:", height=200, key=editor_key, value=st.session_state.coding_answers[q_key]['code'])
    
    if st.button(f"Submit Code: Medium Q2", key=f"submit_{q_key}"):
        handle_code_submission(q_key, code, q_text)
        st.rerun()
        
    st.markdown("---")

    # --- Coding Question 3: SQL BASIC ---
    q_key = 'sql_basic'
    q_text = coding_qs[q_key]
    st.subheader("3. Basic SQL Question (Language: SQL)")
    st.code(q_text)
    
    display_code_status(q_key)
    
    editor_key = f'coding_editor_{q_key}'
    code = st.text_area("Your Solution (SQL Query):", height=200, key=editor_key, value=st.session_state.coding_answers[q_key]['code'])
    
    if st.button(f"Submit Code: SQL Q3", key=f"submit_{q_key}"):
        handle_code_submission(q_key, code, q_text)
        st.rerun()

    st.markdown("---")
    
    # --- Completion Button ---
    if all(st.session_state.coding_submissions.values()):
        if st.button("End Interview and Review Results", type="primary"):
            st.session_state.interview_state = 'COMPLETE'
            st.rerun()
    else:
        st.info("You must submit all coding answers (even if empty) to complete the interview.")

# --- 5. Main Streamlit App Structure (Updated for Scoring Display) ---

st.title("🤖 AI Technical Interview Assistant")
st.caption("Interview System powered by Gemini, designed for automated skill extraction and evaluation.")

if st.session_state.interview_state == 'UPLOAD':
    # ... (UPLOAD logic remains the same)
    st.subheader("Initial Setup: Upload Resume")
    
    input_type = st.radio(
        "Choose Resume Input Type:",
        ("Upload Resume File", "Provide Link (GitHub/LinkedIn)"),
        key="input_type_radio"
    )

    if input_type == "Upload Resume File":
        uploaded_file = st.file_uploader(
            "Upload Your Resume File", 
            type=["pdf", "docx", "png", "jpg", "jpeg"], 
            accept_multiple_files=False,
            key="file_upload_input",
            help="Supports PDF, DOCX, and common image formats."
        )
        st.session_state.file_upload = uploaded_file
        st.session_state.link_input = None
    else:
        st.session_state.link_input = st.text_input(
            "Paste Public Link (e.g., GitHub, publicly visible portfolio URL):",
            key="link_input_text",
            placeholder="https://github.com/username/repo or similar"
        )
        st.session_state.file_upload = None


    if st.button("Generate Interview Questions"):
        
        file_ready = (input_type == "Upload Resume File" and st.session_state.file_upload)
        link_ready = (input_type == "Provide Link (GitHub/LinkedIn)" and st.session_state.link_input and st.session_state.link_input.strip() != "")
        
        if file_ready or link_ready:
            st.session_state.interview_state = 'GENERATING'
            st.rerun() 
            
        else:
            st.warning(f"⚠️ Please provide a valid input to start the generation process.")

elif st.session_state.interview_state == 'GENERATING':
    # ... (GENERATING logic remains the same)
    st.subheader("Generating Interview Plan...")
    
    file_upload = st.session_state.get('file_upload_input') 
    link_input = st.session_state.get('link_input_text')
    json_response = None

    if file_upload:
        with st.spinner("Analyzing uploaded resume and generating questions..."):
            json_response = process_uploaded_file(file_upload)
            
    elif link_input:
        with st.spinner(f"Analyzing content at {link_input} and generating questions..."):
            json_response = process_url_content(link_input)
            
    if json_response:
        start_interview_flow(json_response)
    else:
        st.session_state.interview_state = 'UPLOAD'
        st.rerun()

elif st.session_state.interview_state == 'INTERVIEWING':
    # ... (INTERVIEWING logic remains the same)
    if st.session_state.conceptual_q_index == 0 and not st.session_state.interview_history:
        st.success("✅ Interview Plan Generated Successfully! Proceed to the conceptual phase.")
        st.subheader("Extracted Skills")
        
        skills_list = st.session_state.json_data['skills_extracted']
        cols = st.columns(5)
        for i, skill in enumerate(skills_list):
            with cols[i % 5]:
                st.markdown(f"**`{skill}`**")
        st.markdown("---")
    
    render_conceptual_interview()

elif st.session_state.interview_state == 'CODING':
    # ... (CODING logic remains the same)
    if len(st.session_state.interview_history) == len(st.session_state.conceptual_q_list):
        st.success("✅ Conceptual Interview Complete! Now proceeding to the Coding Phase.")
    render_coding_interview()

elif st.session_state.interview_state == 'COMPLETE':
    st.header("🎉 Interview Complete: Final Review")
    
    # --- SCORING CALCULATIONS ---
    conceptual_stats = st.session_state.scores['conceptual']
    coding_stats = st.session_state.scores['coding']

    avg_conceptual_score = (conceptual_stats['total_score'] / conceptual_stats['count']) if conceptual_stats['count'] > 0 else 0
    avg_coding_score = (coding_stats['total_score'] / coding_stats['count']) if coding_stats['count'] > 0 else 0
    
    total_scores = conceptual_stats['total_score'] + coding_stats['total_score']
    total_count = conceptual_stats['count'] + coding_stats['count']
    overall_avg_score = (total_scores / total_count) if total_count > 0 else 0

    # --- SCORE SUMMARY DISPLAY ---
    st.subheader("🏆 Overall Interview Score")
    
    score_cols = st.columns(3)
    
    with score_cols[0]:
        st.metric(label="Conceptual Average Score (Out of 10)", value=f"{avg_conceptual_score:.1f}")
    
    with score_cols[1]:
        st.metric(label="Coding Average Score (Out of 10)", value=f"{avg_coding_score:.1f}")
        
    with score_cols[2]:
        st.metric(label="Overall Average Score (Out of 10)", value=f"**{overall_avg_score:.1f}**")
        
    st.markdown("---")

    # --- CONCEPTUAL HISTORY ---
    st.subheader("📚 Conceptual Q&A History")
    with st.expander("Review Conceptual Answers and Evaluations"):
        for item in st.session_state.interview_history:
            st.markdown(f"**Q:** {item['question']}")
            st.info(f"**Candidate Answer (STT):** {item['answer']}")
            st.success(f"**AI Evaluation:** {item['evaluation']}")
            
            score_data = item.get('score_data')
            if score_data:
                st.markdown("**Conceptual Score Breakdown (10 points):**")
                st.markdown(f"- **Total Score:** **{score_data['total_score']}/10**")
                st.markdown(f"- Concept Understanding: {score_data['concept_understanding']}/4")
                st.markdown(f"- Use of Example: {score_data['use_of_example']}/3")
                st.markdown(f"- Clarity and Structure: {score_data['clarity_and_structure']}/3")
            else:
                st.warning("Scoring failed for this question.")
            st.markdown("---")
            
    # --- CODING SUBMISSIONS ---
    st.subheader("💻 Coding Submissions")
    for key, data in st.session_state.coding_answers.items():
        code = data['code']
        score_data = data['score']
        status = "Submitted" if data['submission'] else "Skipped/Empty"
        
        st.markdown(f"**{key.replace('_', ' ').title()} Question:** Status: {status}")
        
        if score_data:
            st.markdown(f"**Coding Score:** **{score_data['total_score']}/10**")
            st.markdown(f"**Breakdown:** Logic: {score_data['logic_and_approach']}/5, Complexity: {score_data['complexity']}/3, Syntax: {score_data['syntax_accuracy']}/2")
        else:
            st.warning("No valid score recorded.")
        
        if code:
            lang = 'sql' if key == 'sql_basic' else st.session_state.global_coding_language.lower()
            st.code(code, language=lang)
        else:
            st.info("No code provided.")
        st.markdown("---")
        
    if st.button("Start New Interview"):
        st.session_state.interview_state = 'UPLOAD'
        st.rerun()