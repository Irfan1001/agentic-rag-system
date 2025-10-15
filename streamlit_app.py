import streamlit as st
import time
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.core.rag_orchestrator import MultiAgentRAGOrchestrator

# Page configuration
st.set_page_config(
    page_title="RAG System Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f1f1f;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #007acc;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #28a745;
    }
    .performance-metric {
        font-size: 0.9rem;
        color: #666;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system with caching."""
    return MultiAgentRAGOrchestrator()

def display_analytics(query_history):
    """Display analytics dashboard."""
    st.header("📊 System Analytics")
    
    if not query_history:
        st.info("No queries yet. Start asking questions to see analytics!")
        return
    
    # Create metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Queries", len(query_history))
    
    with col2:
        avg_response_time = sum(q.get('response_time', 0) for q in query_history) / len(query_history)
        st.metric("Avg Response Time", f"{avg_response_time:.2f}s")
    
    with col3:
        avg_sources = sum(q.get('num_sources', 0) for q in query_history) / len(query_history)
        st.metric("Avg Sources Used", f"{avg_sources:.1f}")
    
    with col4:
        cache_hits = sum(1 for q in query_history if q.get('from_cache', False))
        cache_rate = (cache_hits / len(query_history)) * 100 if query_history else 0
        st.metric("Cache Hit Rate", f"{cache_rate:.1f}%")
    
    # Response time chart
    if len(query_history) > 1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Response Time Trend")
            df = pd.DataFrame([
                {
                    'Query': i+1,
                    'Response Time (s)': q.get('response_time', 0),
                    'Sources': q.get('num_sources', 0)
                }
                for i, q in enumerate(query_history)
            ])
            
            fig = px.line(df, x='Query', y='Response Time (s)', 
                         title="Response Time Over Queries",
                         markers=True)
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Sources Distribution")
            source_counts = [q.get('num_sources', 0) for q in query_history]
            fig = px.histogram(x=source_counts, nbins=5, 
                             title="Distribution of Sources Used",
                             labels={'x': 'Number of Sources', 'y': 'Frequency'})
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

def display_system_status(rag_system):
    """Display system status and statistics."""
    st.header("🔧 System Status")
    
    try:
        stats = rag_system.get_system_stats()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Agent Configuration")
            agent_config = stats.get('agent_configuration', {})
            st.json({
                "Active Agent": agent_config.get('active_agent_type', 'Unknown'),
                "LangChain Enabled": agent_config.get('use_langchain_agents', False)
            })
            
        with col2:
            st.subheader("Vector Store Info")
            vector_stats = stats.get('vector_store', {})
            st.json({
                "Documents": vector_stats.get('count', 0),
                "Collection": vector_stats.get('name', 'Unknown')
            })
        
        # Additional system information
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Retrieval Agent")
            retrieval_stats = stats.get('retrieval_agent', {})
            if retrieval_stats:
                st.json({
                    "Agent Type": retrieval_stats.get('agent_type', 'Unknown'),
                    "Default K": retrieval_stats.get('default_k', 4)
                })
        
        with col2:
            st.subheader("Summarizer Agent")
            summarizer_stats = stats.get('summarizer_agent', {})
            if summarizer_stats:
                st.json({
                    "Agent Type": summarizer_stats.get('agent_type', 'Unknown'),
                    "Max Tokens": summarizer_stats.get('max_tokens', 500),
                    "Tools Available": len(summarizer_stats.get('tools_available', []))
                })
        
        # Cache statistics
        cache_stats = stats.get('cache_service', {})
        if cache_stats:
            st.subheader("Cache Performance")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Cache Size", cache_stats.get('cache_size', 0))
            with col2:
                hit_rate = cache_stats.get('hit_rate', 0)
                st.metric("Hit Rate", f"{hit_rate:.1%}" if isinstance(hit_rate, (int, float)) else str(hit_rate))
            with col3:
                st.metric("Total Hits", cache_stats.get('total_hits', 0))
                
    except Exception as e:
        st.error(f"Error retrieving system stats: {e}")

def main():
    """Main application interface."""
    
    # Header
    st.markdown('<div class="main-header">🤖 <span style="color: #007acc; font-weight: 800;">Multi Agent RAG System</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Intelligent Document Retrieval & Summarization</div>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'rag_system' not in st.session_state:
        with st.spinner("🔧 Initializing RAG system..."):
            st.session_state.rag_system = initialize_rag_system()
    
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    
    if 'current_result' not in st.session_state:
        st.session_state.current_result = None
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Query parameters
        st.subheader("Search Settings")
        k_value = st.slider(
            "Max Documents to Search", 
            min_value=1, 
            max_value=10, 
            value=4,
            help="Maximum number of documents to search through. The system automatically finds the most relevant ones."
        )
        st.caption("💡 The system intelligently selects the best documents from your search limit")
        
        use_cache = st.checkbox("Enable Caching", value=True, help="Store results for faster repeated queries")
        
        st.divider()
        
        # System information
        st.header("📊 Quick Stats")
        if st.session_state.query_history:
            last_query = st.session_state.query_history[-1]
            st.metric("Last Response Time", f"{last_query.get('response_time', 0):.2f}s")
            st.metric("Last Sources Used", last_query.get('num_sources', 0))
        
        st.divider()
        
        # Actions
        if st.button("🗑️ Clear History"):
            st.session_state.query_history = []
            st.session_state.current_result = None
            st.rerun()
        
        if st.button("♻️ Clear Cache"):
            st.session_state.rag_system.clear_cache()
            st.success("Cache cleared!")
    
    # Main interface tabs
    tab1, tab2, tab3 = st.tabs(["💬 Query Interface", "📊 Analytics", "🔧 System Status"])
    
    with tab1:
        # Query input
        st.header("Ask Your Question")
        
        query = st.text_area(
            "Enter your question about the documents:",
            height=100,
            placeholder="What would you like to know about the company's technology infrastructure?"
        )
        
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
        
        # Process query
        if search_button and query.strip():
            with st.spinner("🔍 Processing your query..."):
                start_time = time.time()
                
                try:
                    result = st.session_state.rag_system.query(
                        question=query,
                        k=k_value,
                        use_cache=use_cache
                    )
                    
                    response_time = time.time() - start_time
                    
                    # Store in history
                    query_record = {
                        'query': query,
                        'timestamp': datetime.now().isoformat(),
                        'response_time': response_time,
                        'num_sources': result.get('num_sources', 0),
                        'from_cache': result.get('from_cache', False),
                        'result': result
                    }
                    st.session_state.query_history.append(query_record)
                    st.session_state.current_result = result
                    
                except Exception as e:
                    st.error(f"Error processing query: {e}")
                    return
        
        # Display results
        if st.session_state.current_result:
            result = st.session_state.current_result
            
            st.divider()
            st.header("📝 Response")
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Sources Used", result.get('num_sources', 0))
            with col2:
                perf = result.get('performance', {})
                total_time = perf.get('total_time', 0)
                st.metric("Total Time", f"{total_time:.2f}s")
            with col3:
                retrieval_time = perf.get('retrieval_time', 0)
                st.metric("Retrieval", f"{retrieval_time:.2f}s")
            with col4:
                summarization_time = perf.get('summarization_time', 0)
                st.metric("Summarization", f"{summarization_time:.2f}s")
            
            # Main answer
            st.markdown("### Answer")
            st.markdown(result.get('answer', 'No answer provided'))
            
            # Sources
            sources = result.get('sources', [])
            if sources:
                st.markdown("### 📚 Sources")
                
                for i, source in enumerate(sources, 1):
                    with st.expander(f"Source {i}: {source.get('metadata', {}).get('filename', 'Unknown')}"):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            content = source.get('content', '')
                            # Truncate long content
                            if len(content) > 500:
                                content = content[:500] + "..."
                            st.text(content)
                        with col2:
                            relevance = source.get('relevance_score', 0)
                            st.metric("Relevance", f"{relevance:.3f}")
            
            # Cache indicator
            if result.get('from_cache'):
                st.info("⚡ This result was retrieved from cache")
    
    with tab2:
        display_analytics(st.session_state.query_history)
    
    with tab3:
        display_system_status(st.session_state.rag_system)

if __name__ == "__main__":
    main()