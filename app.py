import streamlit as st
import time
import pandas as pd
import PyPDF2  # Import the PDF library
import requests
import plotly.graph_objects as go # Required for Radar Chart
from streamlit_lottie import st_lottie
from streamlit_option_menu import option_menu

# Import your backend logic
from main import JobRecommendationRL, DEGREES, JOB_ROLES, SKILLS, EXPERIENCES

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Career Guide",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 🎨 UI ASSETS & CSS ---
st.markdown("""
    <style>
    /* Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
        color: #e6edf3; /* High contrast light grey text */
        background-color: #0d1117; /* GitHub Dark Dimmed background */
    }
    
    /* Global Background Override */
    .stApp {
        background-color: #0d1117;
    }
    
    /* Card Containers */
    .stForm, .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    
    /* Headers - High Contrast Blue */
    h1, h2, h3 { 
        color: #58a6ff !important; 
        font-weight: 700;
    }
    
    /* Input Labels */
    .stMarkdown label, .stSelectbox label, .stSlider label, .stMultiSelect label {
        color: #e6edf3 !important;
        font-weight: 600;
    }
    
    /* === CUSTOM JOB CARD CSS === */
    .job-card {
        background: linear-gradient(145deg, #1f2428, #161b22);
        border: 1px solid #30363d;
        border-left: 6px solid #238636; /* Green accent */
        padding: 25px;
        border-radius: 10px;
        margin-bottom: 25px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .job-title { 
        font-size: 32px; 
        font-weight: 800; 
        color: #ffffff; 
        margin-bottom: 10px;
        letter-spacing: -0.5px;
    }
    .job-desc {
        color: #c9d1d9;
        font-size: 16px;
        line-height: 1.6;
        margin-top: 10px;
    }
    
    /* Buttons - Green Primary */
    .stButton>button {
        background-color: #238636;
        color: white;
        border-radius: 6px;
        font-weight: 600;
        border: 1px solid rgba(240,246,252,0.1);
        height: 45px;
        transition: all 0.2s;
    }
    .stButton>button:hover { 
        background-color: #2ea043; 
        transform: translateY(-1px);
    }
    
    /* Secondary/Ghost Button for "Extract" */
    .secondary-btn {
        background-color: transparent;
        border: 1px solid #30363d;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HELPER: ICON MAPPING ---
def get_job_icon(job_role):
    # Just returns the icon now, removed salary/difficulty data
    icons = {
        "Data Scientist": "📊",
        "Software Engineer": "💻",
        "Web Developer": "🌐",
        "Machine Learning Engineer": "🤖",
        "DevOps Engineer": "⚙️",
        "default": "💼"
    }
    return icons.get(job_role, icons["default"])

# --- ASSETS LOADER ---
@st.cache_data
def load_lottieurl(url: str):
    try:
        r = requests.get(url)
        return r.json() if r.status_code == 200 else None
    except:
        return None

lottie_ai = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_9wjm14ni.json")
lottie_scan = load_lottieurl("https://assets2.lottiefiles.com/packages/lf20_msdmfngy.json")

# --- INITIALIZE STATE ---
if 'rl_agent' not in st.session_state: st.session_state.rl_agent = JobRecommendationRL()
if 'history_rewards' not in st.session_state: st.session_state.history_rewards = [] 
if 'total_interactions' not in st.session_state: st.session_state.total_interactions = 0
if 'detected_skills' not in st.session_state: st.session_state.detected_skills = []
if 'feedback_submitted' not in st.session_state: st.session_state.feedback_submitted = False

# --- SIDEBAR NAVIGATION ---
with st.sidebar:
    st_lottie(lottie_scan, height=100, key="sidebar_anim")
    
    selected = option_menu(
        "Navigation", ["Career Advisor", "Analytics"], 
        icons=['briefcase', 'bar-chart'], menu_icon="cast", default_index=0,
        styles={
            "container": {"background-color": "#161b22"},
            "icon": {"color": "#58a6ff"}, 
            "nav-link": {"color": "#c9d1d9"},
            "nav-link-selected": {"background-color": "#238636", "color": "white"}
        }
    )
    
    if selected == "Career Advisor":
        st.markdown("---")
        st.subheader("📄 Resume Scan")
        uploaded_file = st.file_uploader("Upload PDF Resume", type=["pdf"])
        
        if uploaded_file and st.button("✨ Extract Skills"):
            try:
                with st.spinner("Parsing document..."):
                    reader = PyPDF2.PdfReader(uploaded_file)
                    text = "".join([p.extract_text() or "" for p in reader.pages]).lower()
                    
                    found = []
                    for s in SKILLS:
                        if s == "C / C++":
                            if "c++" in text or "c/c++" in text: found.append(s)
                        elif s.lower() in text:
                            found.append(s)
                            
                    found = list(set(found))
                    st.session_state.detected_skills = found
                    if found:
                        st.success(f"Successfully extracted {len(found)} skills!")
                    else:
                        st.warning("No known skills found in text.")
            except Exception as e:
                st.error("Error reading PDF.")

# ==========================================
# PAGE 1: CAREER ADVISOR
# ==========================================
if selected == "Career Advisor":
    
    # Header
    col1, col2 = st.columns([1, 4])
    with col1: st_lottie(lottie_ai, height=120, key="main_anim")
    with col2:
        st.title("AI Career Architect")
        st.markdown("### 🚀 Optimize your engineering path")
        st.markdown("Configure your profile below to run the Reinforcement Learning policy.")

    # --- INPUT FORM ---
    with st.container():
        with st.form("main_form"):
            c1, c2 = st.columns(2)
            with c1:
                degree = st.selectbox("Education Level", DEGREES, placeholder="Select Degree", index=None)
                # UPDATED: Initial value set to 0
                experience = st.slider("Years of Experience", 0, 15, 0)
            with c2:
                job_pref = st.selectbox("Target Role Interest", JOB_ROLES, placeholder="Select Role", index=None)
                skills = st.multiselect("Technical Skillset", SKILLS, default=st.session_state.detected_skills, placeholder="Select or Scan Resume")
            
            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("Generate Career Path ⚡", use_container_width=True)

    # --- RESULT LOGIC ---
    if submit:
        if not degree or not job_pref:
            st.error("⚠️ Please select both Education Level and Target Role.")
        else:
            with st.spinner("Agent is calculating optimal policy (Q-Learning)..."):
                time.sleep(1.2) # UX Delay
                d_idx = DEGREES.index(degree)
                j_idx = JOB_ROLES.index(job_pref)
                s_bin = [1 if s in skills else 0 for s in SKILLS]
                
                rec_job, action = st.session_state.rl_agent.recommend_job(d_idx, j_idx, s_bin, experience)
                
                st.session_state.current_result = {
                    'job': rec_job, 'action': action, 'degree': d_idx, 
                    'job_pref': j_idx, 'skills': s_bin, 'experience': experience,
                    'user_skills_list': skills,
                    'degree_name': degree
                }
                st.session_state.feedback_submitted = False
                st.rerun()

    # --- DISPLAY RESULTS DASHBOARD ---
    if 'current_result' in st.session_state:
        res = st.session_state.current_result
        icon = get_job_icon(res['job'])
        
        st.markdown("---")
        st.subheader("🎯 Recommendation Engine Results")
        
        # 1. THE CLEAN JOB CARD (Data Removed)
        st.markdown(f"""
        <div class="job-card">
            <div class="job-title">{icon} {res['job']}</div>
            <div class="job-desc">
                The RL agent has identified this role as the global maximum for your career reward function. 
                It aligns with your <b>{res['degree_name']}</b> and leverages your <b>{len(res['user_skills_list'])} technical skills</b>
                to optimize for long-term career growth.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 2. TWO-COLUMN LAYOUT: VISUALS + FEEDBACK
        c1, c2 = st.columns([1, 1])
        
        # --- LEFT: RADAR CHART (Visual Insight) ---
        with c1:
            st.markdown("##### 📊 Profile Fit Analysis")
            
            # Logic for Chart Data
            categories = ['Tech Skills', 'Experience', 'Education Fit', 'Market Demand', 'Growth Potential']
            
            # Simple heuristic scoring for the demo
            s_score = min((len(res['user_skills_list']) / 5) * 5, 5) # Cap at 5
            e_score = min((res['experience'] / 5) * 5, 5)
            edu_score = 4 if "Master" in res['degree_name'] or "PhD" in res['degree_name'] else 3
            
            fig = go.Figure()
            
            # User Profile Layer
            fig.add_trace(go.Scatterpolar(
                r=[s_score, e_score, edu_score, 3.5, 4],
                theta=categories,
                fill='toself',
                name='Your Profile',
                line_color='#58a6ff',
                fillcolor='rgba(88, 166, 255, 0.2)'
            ))
            
            # Ideal Profile Layer
            fig.add_trace(go.Scatterpolar(
                r=[5, 4, 5, 5, 5],
                theta=categories,
                name='Role Benchmark',
                line_color='#238636',
                line_dash='dot'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 5], color="#8b949e"),
                    bgcolor='rgba(0,0,0,0)'
                ),
                showlegend=True,
                legend=dict(font=dict(color="#c9d1d9")),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#c9d1d9"),
                margin=dict(l=40, r=40, t=20, b=20),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

        # --- RIGHT: FEEDBACK LOOP (Control) ---
        with c2:
            st.markdown("##### 🧠 Model Calibration")
            st.info("The Q-Learning Agent updates its weights based on your validation. Is this recommendation accurate?")
            
            if not st.session_state.feedback_submitted:
                with st.form("fb_form"):
                    # Custom Radio Button styling via standard streamlit
                    rating = st.radio(
                        "Rate this suggestion:", 
                        ["✅ Accurate (+10)", "⚠️ Neutral (0)", "❌ Inaccurate (-15)"], 
                        horizontal=True
                    )
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.form_submit_button("Submit Feedback & Update Weights", use_container_width=True):
                        # Process Feedback
                        rw_map = {"✅ Accurate (+10)": 10, "⚠️ Neutral (0)": 0, "❌ Inaccurate (-15)": -15}
                        val = rw_map[rating]
                        
                        st.session_state.rl_agent.provide_feedback(
                            res['degree'], res['job_pref'], res['skills'], res['experience'], res['action'], val
                        )
                        st.session_state.history_rewards.append(val)
                        st.session_state.total_interactions += 1
                        st.session_state.feedback_submitted = True
                        st.rerun()
            else:
                # Success State
                st.success("Feedback recorded! Agent epsilon and Q-table updated.")
                st.markdown(f"""
                    <div style="font-family:monospace; color:#58a6ff; font-size:13px; background:#0d1117; padding:10px; border-radius:5px;">
                    > Reward Received: {st.session_state.history_rewards[-1]}<br>
                    > Total Episodes: {st.session_state.total_interactions}<br>
                    > Status: Ready for next query
                    </div>
                """, unsafe_allow_html=True)
                
                if st.button("🔄 Start New Search", use_container_width=True):
                    del st.session_state.current_result
                    st.rerun()

# ==========================================
# PAGE 2: ANALYTICS
# ==========================================
elif selected == "Analytics":
    st.title("📊 Agent Performance Analytics")
    st.markdown("Tracking the Reinforcement Learning agent's adaptation over time.")
    st.divider()
    
    if st.session_state.history_rewards:
        # KPI Cards
        k1, k2, k3 = st.columns(3)
        total_r = sum(st.session_state.history_rewards)
        avg_r = total_r / len(st.session_state.history_rewards)
        
        k1.metric("Cumulative Reward", total_r)
        k2.metric("Total Decisions", st.session_state.total_interactions)
        k3.metric("Avg. Precision Score", f"{avg_r:.1f}")
        
        st.markdown("### 📈 Reward History")
        
        # Simple Line Chart for Analytics
        data = pd.DataFrame({"Attempt": range(1, len(st.session_state.history_rewards)+1), "Score": st.session_state.history_rewards})
        
        # Use Plotly for Dark Theme compatibility
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data['Attempt'], y=data['Score'], mode='lines+markers', line=dict(color='#58a6ff', width=3)))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c9d1d9"),
            xaxis=dict(showgrid=False, title="Interaction #"),
            yaxis=dict(showgrid=True, gridcolor="#30363d", title="Reward Points")
        )
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("No data available. Use the Career Advisor to generate interactions.")
        
    st.markdown("---")
    if st.button("🗑️ Reset Agent Memory"):
        st.session_state.rl_agent = JobRecommendationRL()
        st.session_state.history_rewards = []
        st.session_state.total_interactions = 0
        st.session_state.feedback_submitted = False
        st.session_state.detected_skills = []
        if 'current_result' in st.session_state:
            del st.session_state.current_result
        st.success("Memory cleared!")
        time.sleep(1)
        st.rerun()