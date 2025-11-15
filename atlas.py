import streamlit as st
import pandas as pd
import duckdb
from embedding_atlas.streamlit import embedding_atlas
from embedding_atlas.projection import compute_text_projection

st.set_page_config(layout="wide")

# Sidebar controls
with st.sidebar:
    st.title("🌍 Embedding Atlas")
    st.header("Configuration")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    # Text column selection
    if uploaded_file is not None:
        df_preview = pd.read_csv(uploaded_file)
        text_columns = df_preview.select_dtypes(include=['object']).columns.tolist()
        
        if text_columns:
            text_column = st.selectbox(
                "Select text column for embedding",
                options=text_columns,
                help="Choose the column containing text data to visualize"
            )
        else:
            st.error("No text columns found in CSV")
            text_column = None
    
    # Process button
    process_button = st.button("🚀 Generate Atlas", type="primary")

# Initialize session state
if 'processed_df' not in st.session_state:
    st.session_state['processed_df'] = None
if 'text_column' not in st.session_state:
    st.session_state['text_column'] = None

# Main processing
if uploaded_file is not None and text_column is not None:
    # Load data
    if st.session_state['processed_df'] is None:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df)} records")
    else:
        df = st.session_state['processed_df']
    
    if process_button:
        with st.spinner("Processing embeddings and projections..."):
            # Clean data - remove rows without text in selected column
            df_sample = df.dropna(subset=[text_column]).copy()
            st.info(f"Processing {len(df_sample)} text entries...")
            
            # Compute text embeddings and 2D projection
            try:
                compute_text_projection(
                    df_sample, 
                    text=text_column,
                    x="projection_x", 
                    y="projection_y", 
                    neighbors="neighbors"
                )
                
                st.session_state['processed_df'] = df_sample
                st.session_state['text_column'] = text_column
                st.success("✨ Atlas generated successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
                st.info("Make sure you have installed: pip install embedding-atlas")
                st.stop()

# Visualization with Embedding Atlas
if st.session_state['processed_df'] is not None:
    df_viz = st.session_state['processed_df']
    text_col = st.session_state['text_column']
    
    # Create the Embedding Atlas component
    try:
        value = embedding_atlas(
            df_viz,
            text=text_col,
            x="projection_x",
            y="projection_y",
            neighbors="neighbors",
        )
        
        # Handle selection
        if value and "predicate" in value:
            predicate = value.get("predicate")
            
            if predicate is not None:
                st.subheader("📊 Selected Records")
                
                # Query the data frame with the SQL predicate
                try:
                    selection = duckdb.query_df(
                        df_viz, "dataframe", 
                        "SELECT * FROM dataframe WHERE " + predicate
                    ).df()
                    
                    st.success(f"Selected {len(selection)} records")
                    st.dataframe(selection)
                    
                    # Download selection
                    st.download_button(
                        label="📥 Download Selected Records",
                        data=selection.to_csv(index=False).encode('utf-8'),
                        file_name='selected_records.csv',
                        mime='text/csv'
                    )
                    
                except Exception as e:
                    st.error(f"Error querying selection: {str(e)}")
        
        # Download full embeddings
        st.download_button(
            label="📥 Download All Embeddings",
            data=df_viz.to_csv(index=False).encode('utf-8'),
            file_name='embeddings_full.csv',
            mime='text/csv'
        )
        
    except Exception as e:
        st.error(f"❌ Error rendering Embedding Atlas: {str(e)}")
        st.info("Make sure embedding-atlas is properly installed")

else:
    st.info("👆 Upload your CSV file, select a text column, and click 'Generate Atlas' to begin")

st.markdown("---")
st.markdown("Built with [Apple Embedding Atlas](https://apple.github.io/embedding-atlas/)")
