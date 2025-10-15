#!/bin/bash
# Run the Streamlit Multi-Agent RAG App

echo "🚀 Starting LangChain Multi-Agent RAG Streamlit App..."
echo "🌐 Open your browser to: http://localhost:8501"
echo "📊 Features: Summary Mode, Exact Info Mode, Analytics Dashboard"
echo ""

# Set environment variables for better Streamlit experience
export STREAMLIT_SERVER_HEADLESS=true
export STREAMLIT_SERVER_PORT=8501
export STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Navigate to the project directory
cd "$(dirname "$0")"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "🚀 Starting LangChain Multi-Agent RAG Streamlit Demo..."
echo "📍 Open your browser to: http://localhost:8501"
echo "⏹️  Press Ctrl+C to stop the server"

# Launch Streamlit app
streamlit run streamlit_app.py