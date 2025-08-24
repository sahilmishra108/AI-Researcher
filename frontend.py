import streamlit as st
from ai_researcher_2 import INITIAL_PROMPT, graph, config
from pathlib import Path
import logging
from langchain_core.messages import AIMessage
import os
import time
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Simple CSS
st.markdown("""
<style>
    .status-success { color: #28a745; font-weight: bold; }
    .status-warning { color: #ffc107; font-weight: bold; }
    .status-error { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 🧠 AI Research Assistant")
    st.markdown("---")
    
    # Status check
    st.markdown("### 📊 System Status")
    
    # Check API key
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key and api_key != "your_google_api_key_here":
        st.markdown('<p class="status-success">✅ Google API Key: Configured</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-error">❌ Google API Key: Not Configured</p>', unsafe_allow_html=True)
    
    # Check LaTeX compiler
    import shutil
    if shutil.which("pdflatex") or shutil.which("tectonic") or shutil.which("xelatex"):
        st.markdown('<p class="status-success">✅ LaTeX Compiler: Available</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-warning">⚠️ LaTeX Compiler: Not Found</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick actions
    st.markdown("### ⚡ Quick Actions")
    
    if st.button("🔍 Search Papers", use_container_width=True):
        st.session_state.quick_action = "search"
    
    if st.button("📄 Generate Paper", use_container_width=True):
        st.session_state.quick_action = "generate"
    
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.quick_action = None
        st.rerun()
    
    st.markdown("---")
    
    # Research topics suggestions
    st.markdown("### 💡 Research Topics")
    topics = [
        "Machine Learning",
        "Natural Language Processing", 
        "Computer Vision",
        "Robotics",
        "Quantum Computing",
        "Cybersecurity",
        "Data Science",
        "Artificial Intelligence"
    ]
    
    selected_topic = st.selectbox("Choose a topic:", ["Select a topic..."] + topics)
    if selected_topic != "Select a topic...":
        st.session_state.suggested_topic = selected_topic
    
    st.markdown("---")
    
    # Settings
    st.markdown("### ⚙️ Settings")
    st.session_state.max_papers = st.slider("Max papers to search:", 3, 10, 5)
    st.session_state.show_debug = st.checkbox("Show debug info", value=False)

# Simple header
st.title("🧠 AI Research Assistant")
st.markdown("Your intelligent companion for research paper discovery, analysis, and generation")

# Check if API key is configured
if not api_key or api_key == "your_google_api_key_here":
    st.error("❌ **Setup Required**: Google API key not configured!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("""
        **To use this AI Research Assistant:**
        
        1. Get a Google API key from: https://makersuite.google.com/app/apikey
        2. Create a `.env` file in this directory with:
           ```
           GOOGLE_API_KEY=your_actual_api_key_here
           ```
        3. Restart the app
        
        **Example .env file content:**
        ```
        GOOGLE_API_KEY=AIzaSyC...
        ```
        """)
    
    with col2:
        st.markdown("**🎯 Features:**")
        st.markdown("- 🔍 Search arXiv papers")
        st.markdown("- 📖 Read PDF content") 
        st.markdown("- ✍️ Generate research papers")
        st.markdown("- 📄 Export to PDF")
    
    st.stop()

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    logger.info("Initialized chat history")

if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

if "quick_action" not in st.session_state:
    st.session_state.quick_action = None

if "suggested_topic" not in st.session_state:
    st.session_state.suggested_topic = None

# Display chat history
st.markdown("### 💬 Research Conversation")

# Show suggested topic if available
if st.session_state.suggested_topic:
    st.info(f"💡 **Suggested Topic**: {st.session_state.suggested_topic}")
    if st.button(f"Start researching {st.session_state.suggested_topic}"):
        st.session_state.chat_history.append({"role": "user", "content": f"I want to research {st.session_state.suggested_topic}"})
        st.session_state.suggested_topic = None
        st.rerun()

# Display chat messages
for message in st.session_state.chat_history:
    if message["role"] == "user":
        st.markdown(f"**You:** {message['content']}")
    else:
        st.markdown(f"**AI Assistant:** {message['content']}")
        st.markdown("---")

# Handle quick actions
if st.session_state.quick_action == "search":
    st.session_state.chat_history.append({"role": "user", "content": "Search for recent papers in machine learning"})
    st.session_state.quick_action = None
    st.rerun()
elif st.session_state.quick_action == "generate":
    st.session_state.chat_history.append({"role": "user", "content": "Generate a research paper outline"})
    st.session_state.quick_action = None
    st.rerun()

# Chat input
st.markdown("---")
user_input = st.chat_input("What research topic would you like to explore? (e.g., 'Search for papers about transformers')")

if user_input:
    # Log and display user input
    logger.info(f"User input: {user_input}")
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Display user message immediately
    st.markdown(f"**You:** {user_input}")

    # Prepare input for the agent
    chat_input = {"messages": [{"role": "system", "content": INITIAL_PROMPT}] + st.session_state.chat_history}
    logger.info("Starting agent processing...")

    try:
        # Stream agent response
        full_response = ""
        message_placeholder = st.empty()
        
        with st.spinner("🧠 AI is thinking..."):
            for s in graph.stream(chat_input, config, stream_mode="values"):
                message = s["messages"][-1]
                
                # Handle tool calls (log only)
                if getattr(message, "tool_calls", None):
                    for tool_call in message.tool_calls:
                        logger.info(f"Tool call: {tool_call['name']}")
                        if st.session_state.show_debug:
                            st.sidebar.info(f"🔧 Tool: {tool_call['name']}")
                
                # Handle assistant response
                if isinstance(message, AIMessage) and message.content:
                    text_content = message.content if isinstance(message.content, str) else str(message.content) 
                    full_response += text_content + " "
                    
                    # Display with simple formatting
                    message_placeholder.markdown(f"**AI Assistant:** {full_response}")

        # Add final response to history
        if full_response:
            st.session_state.chat_history.append({"role": "assistant", "content": full_response})
            
    except Exception as e:
        logger.error(f"Error in agent processing: {str(e)}")
        st.error(f"❌ An error occurred: {str(e)}")
        st.info("💡 Make sure your Google API key is valid and you have internet connection.")

# Simple footer
st.markdown("---")
st.markdown("**🔍 Features:** arXiv Search • PDF Analysis • Paper Generation • LaTeX Export")

# Debug info (if enabled)
if st.session_state.show_debug:
    st.markdown("---")
    st.markdown("### 🔧 Debug Information")
    st.json({
        "chat_history_length": len(st.session_state.chat_history),
        "api_key_configured": bool(api_key and api_key != "your_google_api_key_here"),
        "latex_compiler_available": bool(shutil.which("pdflatex") or shutil.which("tectonic") or shutil.which("xelatex")),
        "session_state_keys": list(st.session_state.keys())
    })