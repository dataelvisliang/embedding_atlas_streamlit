import streamlit as st
import pandas as pd
import duckdb
from embedding_atlas.streamlit import embedding_atlas
from embedding_atlas.projection import compute_text_projection

st.set_page_config(layout="wide")

# st.title("Embedding Atlas")
# st.markdown("Explore wine descriptions using Apple's Embedding Atlas")

# Sidebar controls
with st.sidebar:
    st.title("🌍Embedding Atlas")
    st.header("Configuration")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    # Process button
    process_button = st.button("🚀 Generate Atlas", type="primary")

# Initialize session state
if 'processed_df' not in st.session_state:
    st.session_state['processed_df'] = None

# Main processing
if uploaded_file is not None:
    # Load data
    if st.session_state['processed_df'] is None:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df)} wine records")
        
        # # Show sample
        # with st.expander("View raw data sample"):
        #     st.dataframe(df.head(10))
    else:
        df = st.session_state['processed_df']
    
    if process_button:
        with st.spinner("Processing embeddings and projections..."):
            # Check for description column
            if 'description' not in df.columns:
                st.error("❌ CSV must have a 'description' column")
                st.stop()
            
            # Clean data - remove rows without descriptions
            df_sample = df.dropna(subset=['description']).copy()
            st.info(f"Processing {len(df_sample)} wine descriptions...")
            
            # Compute text embeddings and 2D projection
            try:
                compute_text_projection(
                    df_sample, 
                    text="description",
                    x="projection_x", 
                    y="projection_y", 
                    neighbors="neighbors"
                )
                
                st.session_state['processed_df'] = df_sample
                st.success("✨ Atlas generated successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
                st.info("Make sure you have installed: pip install embedding-atlas")
                st.stop()

# Visualization with Embedding Atlas
if st.session_state['processed_df'] is not None:
    df_viz = st.session_state['processed_df']
    
    # st.header("🗺️ Interactive Embedding Atlas")
    
    # Create the Embedding Atlas component
    try:
        value = embedding_atlas(
            df_viz,
            text="description",
            x="projection_x",
            y="projection_y",
            neighbors="neighbors",
            # labels="automatic"        
            )
        
        # Handle selection
        if value and "predicate" in value:
            predicate = value.get("predicate")
            
            if predicate is not None:
                st.subheader("📊 Selected Wines")
                
                # Query the data frame with the SQL predicate
                try:
                    selection = duckdb.query_df(
                        df_viz, "dataframe", 
                        "SELECT * FROM dataframe WHERE " + predicate
                    ).df()
                    
                    st.success(f"Selected {len(selection)} wines")
                    st.dataframe(selection)
                    
                    # Download selection
                    st.download_button(
                        label="📥 Download Selected Wines",
                        data=selection.to_csv(index=False).encode('utf-8'),
                        file_name='selected_wines.csv',
                        mime='text/csv'
                    )
                    
                except Exception as e:
                    st.error(f"Error querying selection: {str(e)}")
        
        # Download full embeddings
        st.download_button(
            label="📥 Download All Embeddings",
            data=df_viz.to_csv(index=False).encode('utf-8'),
            file_name='wine_embeddings_full.csv',
            mime='text/csv'
        )
        
    except Exception as e:
        st.error(f"❌ Error rendering Embedding Atlas: {str(e)}")
        st.info("Make sure embedding-atlas is properly installed")

else:
    st.info("👆 Upload your wine data CSV and click 'Generate Atlas' to begin")
    
    # # Instructions
    # with st.expander("ℹ️ How to use"):
    #     st.markdown("""
    #     ## Setup
        
    #     ```bash
    #     pip install embedding-atlas streamlit pandas duckdb
    #     ```
        
    #     ## Usage
        
    #     1. **Upload CSV**: Must have a `description` column
    #     2. **Configure**: Select sample size
    #     3. **Generate**: Click the button to create the atlas
    #     4. **Explore**: 
    #        - Zoom in/out to see labels at different levels
    #        - Click and drag to select regions
    #        - Hover over points for details
    #     5. **Export**: Download selections or full embeddings
        
    #     Labels appear automatically at different zoom levels based on density.
    #     """)

st.markdown("---")
st.markdown("Built with [Apple Embedding Atlas](https://apple.github.io/embedding-atlas/)")

# cd "C:\Users\liang\Desktop\ML Notebooks\Atlas"
# python -m streamlit run atlas.py
