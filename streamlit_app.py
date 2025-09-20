import streamlit as st
import json
import os
import sys
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Add the agents directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'agents'))

# Import all agents
from agents.agent_load import create_agent as create_load_agent
from agents.agent_understand import create_agent as create_understand_agent
from agents.agent_missing import create_agent as create_missing_agent
from agents.agent_duplicates import create_agent as create_duplicates_agent
from agents.agent_types import create_agent as create_types_agent
from agents.agent_univariate import create_agent as create_univariate_agent
from agents.agent_bimulti import create_agent as create_bimulti_agent
from agents.agent_outliers import create_agent as create_outliers_agent
from agents.agent_features import create_agent as create_features_agent
from agents.agent_save import create_agent as create_save_agent
from agents.base import CTX, ARTIFACT_DIR

# Pipeline configuration
PIPELINE_STEPS = [
    {
        "id": "load",
        "name": "Load Data",
        "description": "Auto-discover files, infer train/test splits",
        "agent": create_load_agent,
        "required_params": ["data_dir"],
        "optional_params": ["patterns", "merge_on", "infer_train_test", "random_split_if_missing", "split_seed"]
    },
    {
        "id": "understand",
        "name": "Understand Data",
        "description": "Analyze shape, dtypes, missing values, basic stats",
        "agent": create_understand_agent,
        "required_params": [],
        "optional_params": ["use"]
    },
    {
        "id": "missing",
        "name": "Handle Missing Values",
        "description": "Impute or drop missing values",
        "agent": create_missing_agent,
        "required_params": [],
        "optional_params": ["use", "strategy", "columns"]
    },
    {
        "id": "duplicates",
        "name": "Remove Duplicates",
        "description": "Remove duplicate rows",
        "agent": create_duplicates_agent,
        "required_params": [],
        "optional_params": ["use", "subset", "keep"]
    },
    {
        "id": "types",
        "name": "Convert Data Types",
        "description": "Set correct data types",
        "agent": create_types_agent,
        "required_params": [],
        "optional_params": ["use", "mapping"]
    },
    {
        "id": "univariate",
        "name": "Univariate Analysis",
        "description": "Create histograms, boxplots, count plots",
        "agent": create_univariate_agent,
        "required_params": [],
        "optional_params": ["use", "max_plots"]
    },
    {
        "id": "bimulti",
        "name": "Bi/Multivariate Analysis",
        "description": "Create correlation heatmaps and scatter matrices",
        "agent": create_bimulti_agent,
        "required_params": [],
        "optional_params": ["use", "sample"]
    },
    {
        "id": "outliers",
        "name": "Handle Outliers",
        "description": "Detect and treat outliers using IQR method",
        "agent": create_outliers_agent,
        "required_params": [],
        "optional_params": ["use", "columns", "method"]
    },
    {
        "id": "features",
        "name": "Feature Engineering",
        "description": "Encode categorical variables and scale features",
        "agent": create_features_agent,
        "required_params": [],
        "optional_params": ["use", "categorical", "numeric", "drop", "scale"]
    },
    {
        "id": "save",
        "name": "Save Cleaned Data",
        "description": "Save processed data to CSV files",
        "agent": create_save_agent,
        "required_params": [],
        "optional_params": ["use", "path"]
    }
]

def initialize_session_state():
    """Initialize session state variables"""
    if 'pipeline_status' not in st.session_state:
        st.session_state.pipeline_status = {step['id']: 'pending' for step in PIPELINE_STEPS}
    if 'pipeline_results' not in st.session_state:
        st.session_state.pipeline_results = {}
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 0
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False

def create_pipeline_flow_diagram():
    """Create a visual flow diagram of the pipeline"""
    fig = go.Figure()
    
    # Define positions for each step
    positions = {
        'load': (1, 5),
        'understand': (2, 5),
        'missing': (3, 5),
        'duplicates': (4, 5),
        'types': (5, 5),
        'univariate': (6, 5),
        'bimulti': (7, 5),
        'outliers': (8, 5),
        'features': (9, 5),
        'save': (10, 5)
    }
    
    # Add nodes
    for step in PIPELINE_STEPS:
        x, y = positions[step['id']]
        status = st.session_state.pipeline_status[step['id']]
        
        # Color based on status
        color_map = {
            'pending': 'lightgray',
            'running': 'orange',
            'completed': 'green',
            'error': 'red',
            'skipped': 'yellow'
        }
        
        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode='markers+text',
            marker=dict(size=50, color=color_map.get(status, 'lightgray')),
            text=[step['name']],
            textposition="middle center",
            textfont=dict(size=10),
            name=step['name'],
            hovertemplate=f"<b>{step['name']}</b><br>Status: {status}<br>{step['description']}<extra></extra>"
        ))
    
    # Add arrows between steps
    for i in range(len(PIPELINE_STEPS) - 1):
        current_id = PIPELINE_STEPS[i]['id']
        next_id = PIPELINE_STEPS[i + 1]['id']
        
        x1, y1 = positions[current_id]
        x2, y2 = positions[next_id]
        
        fig.add_annotation(
            x=x2, y=y2,
            ax=x1, ay=y1,
            xref="x", yref="y",
            axref="x", ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="black"
        )
    
    fig.update_layout(
        title="EDA Pipeline Flow",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=800,
        height=400,
        showlegend=False
    )
    
    return fig

def get_step_status_icon(status: str) -> str:
    """Get emoji icon for step status"""
    status_icons = {
        'pending': '⏳',
        'running': '🔄',
        'completed': '✅',
        'error': '❌',
        'skipped': '⏭️'
    }
    return status_icons.get(status, '❓')

def run_agent_step(step_config: Dict, params: Dict) -> Tuple[bool, str]:
    """Run a single agent step and return success status and result"""
    try:
        agent = step_config['agent']()
        
        # Convert params to JSON string
        payload = json.dumps(params)
        
        # Get the tool function from the agent
        tools = agent.tools
        if not tools:
            return False, "No tools found in agent"
        
        # Find the main tool (usually the first one)
        main_tool = tools[0]
        
        # Execute the tool
        result = main_tool.func(payload)
        
        return True, result
        
    except Exception as e:
        return False, str(e)

def main():
    st.set_page_config(
        page_title="EDA Pipeline Manager",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 EDA Pipeline Manager")
    st.markdown("Manage and monitor your data exploration pipeline with multiple specialized agents.")
    
    initialize_session_state()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Pipeline Overview", "Step Execution", "Data Preview", "Artifacts"])
    
    with tab1:
        st.header("Pipeline Flow")
        
        # Show pipeline flow diagram
        fig = create_pipeline_flow_diagram()
        st.plotly_chart(fig, use_container_width=True)
        
        # Show status summary
        col1, col2, col3, col4 = st.columns(4)
        
        completed = sum(1 for status in st.session_state.pipeline_status.values() if status == 'completed')
        pending = sum(1 for status in st.session_state.pipeline_status.values() if status == 'pending')
        errors = sum(1 for status in st.session_state.pipeline_status.values() if status == 'error')
        
        col1.metric("Completed", completed)
        col2.metric("Pending", pending)
        col3.metric("Errors", errors)
        col4.metric("Total Steps", len(PIPELINE_STEPS))
        
        # Show detailed status table
        st.subheader("Step Status")
        status_data = []
        for step in PIPELINE_STEPS:
            status_data.append({
                'Step': step['name'],
                'Status': f"{get_step_status_icon(st.session_state.pipeline_status[step['id']])} {st.session_state.pipeline_status[step['id']].title()}",
                'Description': step['description']
            })
        
        status_df = pd.DataFrame(status_data)
        st.dataframe(status_df, use_container_width=True)
    
    with tab2:
        st.header("Execute Pipeline Steps")
        
        # Data directory input
        st.subheader("Configuration")
        data_dir = st.text_input("Data Directory", value="./data", help="Directory containing your data files")
        
        if st.button("Initialize Pipeline", type="primary"):
            if not os.path.exists(data_dir):
                st.error(f"Data directory '{data_dir}' does not exist!")
            else:
                st.session_state.data_dir = data_dir
                st.success(f"Pipeline initialized with data directory: {data_dir}")
        
        # Step execution
        if 'data_dir' in st.session_state:
            st.subheader("Execute Steps")
            
            # Show current step
            current_step_config = PIPELINE_STEPS[st.session_state.current_step]
            st.info(f"Current Step: {current_step_config['name']}")
            
            # Step parameters
            with st.expander(f"Configure {current_step_config['name']}", expanded=True):
                params = {}
                
                # Add data_dir for load step
                if current_step_config['id'] == 'load':
                    params['data_dir'] = st.session_state.data_dir
                
                # Add other parameters based on step
                if current_step_config['id'] == 'missing':
                    params['strategy'] = st.selectbox("Strategy", ["drop", "mean", "median", "mode"], index=0)
                    params['use'] = st.selectbox("Use", ["train", "test", "combined", None], index=0)
                
                elif current_step_config['id'] == 'duplicates':
                    params['keep'] = st.selectbox("Keep", ["first", "last", "False"], index=0)
                    params['use'] = st.selectbox("Use", ["train", "test", "combined", None], index=0)
                
                elif current_step_config['id'] == 'types':
                    params['use'] = st.selectbox("Use", ["train", "test", "combined", None], index=0)
                    st.info("Type mapping will be auto-detected")
                
                elif current_step_config['id'] in ['univariate', 'bimulti', 'outliers', 'features']:
                    params['use'] = st.selectbox("Use", ["train", "test", "combined", None], index=0)
                
                elif current_step_config['id'] == 'save':
                    params['use'] = st.selectbox("Save", ["train", "test", "combined", "all", None], index=3)
                
                else:
                    params['use'] = st.selectbox("Use", ["train", "test", "combined", None], index=0)
            
            # Execute step button
            col1, col2, col3 = st.columns([1, 1, 2])
            
            with col1:
                if st.button("Execute Step", type="primary"):
                    st.session_state.pipeline_status[current_step_config['id']] = 'running'
                    
                    with st.spinner(f"Running {current_step_config['name']}..."):
                        success, result = run_agent_step(current_step_config, params)
                    
                    if success:
                        st.session_state.pipeline_status[current_step_config['id']] = 'completed'
                        st.session_state.pipeline_results[current_step_config['id']] = result
                        st.success(f"✅ {current_step_config['name']} completed successfully!")
                        
                        # Move to next step
                        if st.session_state.current_step < len(PIPELINE_STEPS) - 1:
                            st.session_state.current_step += 1
                            st.rerun()
                    else:
                        st.session_state.pipeline_status[current_step_config['id']] = 'error'
                        st.error(f"❌ {current_step_config['name']} failed: {result}")
            
            with col2:
                if st.button("Skip Step"):
                    st.session_state.pipeline_status[current_step_config['id']] = 'skipped'
                    if st.session_state.current_step < len(PIPELINE_STEPS) - 1:
                        st.session_state.current_step += 1
                        st.rerun()
            
            with col3:
                if st.button("Reset Pipeline"):
                    st.session_state.pipeline_status = {step['id']: 'pending' for step in PIPELINE_STEPS}
                    st.session_state.pipeline_results = {}
                    st.session_state.current_step = 0
                    st.rerun()
            
            # Show result
            if current_step_config['id'] in st.session_state.pipeline_results:
                st.subheader("Last Result")
                result = st.session_state.pipeline_results[current_step_config['id']]
                try:
                    result_json = json.loads(result)
                    st.json(result_json)
                except:
                    st.text(result)
    
    with tab3:
        st.header("Data Preview")
        
        if hasattr(CTX, 'df') and CTX.df is not None:
            st.subheader("Current Data")
            st.dataframe(CTX.df.head(10))
            st.info(f"Shape: {CTX.df.shape}")
            
            if hasattr(CTX, 'train_df') and CTX.train_df is not None:
                st.subheader("Train Data")
                st.dataframe(CTX.train_df.head(10))
                st.info(f"Train Shape: {CTX.train_df.shape}")
            
            if hasattr(CTX, 'test_df') and CTX.test_df is not None:
                st.subheader("Test Data")
                st.dataframe(CTX.test_df.head(10))
                st.info(f"Test Shape: {CTX.test_df.shape}")
        else:
            st.info("No data loaded yet. Please run the Load step first.")
    
    with tab4:
        st.header("Generated Artifacts")
        
        if os.path.exists(ARTIFACT_DIR):
            artifacts = list(Path(ARTIFACT_DIR).glob("*"))
            
            if artifacts:
                st.subheader("Available Artifacts")
                
                # Group by type
                plots = [f for f in artifacts if f.suffix in ['.png', '.jpg', '.jpeg']]
                csvs = [f for f in artifacts if f.suffix == '.csv']
                
                if plots:
                    st.subheader("📊 Plots")
                    for plot in plots:
                        st.image(str(plot), caption=plot.name, use_column_width=True)
                
                if csvs:
                    st.subheader("📄 CSV Files")
                    for csv in csvs:
                        st.download_button(
                            label=f"Download {csv.name}",
                            data=csv.read_text(),
                            file_name=csv.name,
                            mime="text/csv"
                        )
            else:
                st.info("No artifacts generated yet. Run some analysis steps to generate plots and files.")
        else:
            st.info("Artifacts directory not found. Run some analysis steps to generate artifacts.")

if __name__ == "__main__":
    main()
