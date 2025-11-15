# 🌍 Embedding Atlas Visualizer

A Streamlit application for visualizing and exploring text embeddings using Apple's Embedding Atlas. Upload any CSV with text data and instantly create an interactive 2D map of your content based on semantic similarity.

## Features

- 📊 **Upload any CSV** - Works with any dataset containing text columns
- 🎯 **Dynamic column selection** - Choose which text column to visualize
- 🗺️ **Interactive exploration** - Zoom, pan, and select regions of interest
- 🔍 **Semantic clustering** - Similar texts appear closer together
- 💾 **Export selections** - Download selected subsets or full embeddings
- ⚡ **Fast processing** - Powered by Apple's efficient embedding algorithms

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install required dependencies:

```bash
pip install streamlit pandas duckdb embedding-atlas
```

## Usage

### Starting the App

Navigate to the directory containing `atlas.py` and run:

```bash
streamlit run atlas.py
```

Or with full path:

```bash
python -m streamlit run /path/to/atlas.py
```

### Step-by-Step Guide

1. **Upload CSV File**
   - Click the file uploader in the sidebar
   - Select a CSV file with text data

2. **Select Text Column**
   - Choose which column contains the text you want to visualize
   - The app automatically detects all text columns

3. **Generate Atlas**
   - Click the "🚀 Generate Atlas" button
   - Wait for embeddings and projections to compute
   - This may take a moment depending on dataset size

4. **Explore the Visualization**
   - **Zoom**: Scroll to zoom in/out
   - **Pan**: Click and drag to move around
   - **Select**: Click and drag to select a region
   - **Hover**: Mouse over points to see details
   - Labels appear automatically at different zoom levels

5. **Export Data**
   - Download selected records as CSV
   - Download full dataset with embeddings

## Data Requirements

Your CSV file should:
- Contain at least one text column (strings)
- Have clean, non-empty text entries
- Be in standard CSV format

### Example CSV Structure

```csv
id,title,description,category
1,Item A,This is a description of item A,Tech
2,Item B,Another description here,Health
3,Item C,Yet another text entry,Education
```

You can then select `description` or `title` as the text column to visualize.

## How It Works

1. **Text Embedding**: Converts text into high-dimensional numerical vectors that capture semantic meaning
2. **Dimensionality Reduction**: Projects embeddings into 2D space while preserving relationships
3. **Neighbor Computation**: Identifies similar items for better visualization
4. **Interactive Rendering**: Uses Embedding Atlas for smooth, scalable visualization

## Technical Details

- **Embedding Method**: Apple's Embedding Atlas (efficient transformers)
- **Projection**: UMAP-style algorithm for 2D visualization
- **Selection**: SQL-based filtering with DuckDB
- **Framework**: Streamlit for interactive web interface

## Troubleshooting

### Common Issues

**"No text columns found"**
- Ensure your CSV has columns with string/text data
- Check that columns aren't entirely numeric

**"Error during processing"**
- Verify embedding-atlas is installed: `pip install embedding-atlas`
- Check that your text column has non-empty values
- Try with a smaller dataset first

**Slow performance**
- Large datasets (>10,000 rows) may take several minutes
- Consider sampling your data for initial exploration

## Use Cases

- **Content Analysis**: Explore article, review, or document collections
- **Customer Feedback**: Visualize survey responses or support tickets
- **Product Catalogs**: Map product descriptions by similarity
- **Research**: Analyze scientific abstracts or papers
- **Social Media**: Cluster posts, comments, or tweets
- **Email Analysis**: Organize and explore email content

## Credits

Built with [Apple Embedding Atlas](https://apple.github.io/embedding-atlas/)

## License

This project uses the Embedding Atlas library. Please refer to the original library's license for usage terms.
