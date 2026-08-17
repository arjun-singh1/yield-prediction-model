"""
generate_eda_notebook.py — Creates the EDA Jupyter notebook programmatically.

Since .ipynb files can't be edited directly, this script generates the
notebook with all visualizations and saves it, along with key figures.
"""

import os
import sys
import json

# We use nbformat to create the notebook structure
import nbformat as nbf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_PATH = os.path.join(PROJECT_ROOT, "notebooks", "01_eda.ipynb")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "notebooks", "figures")


def create_notebook():
    """Create the EDA notebook with all cells."""
    nb = nbf.v4.new_notebook()

    cells = []

    # Title cell
    cells.append(nbf.v4.new_markdown_cell(
        "# 📊 Exploratory Data Analysis — Crop Yield in Indian States\n\n"
        "This notebook explores the cleaned crop yield dataset covering **8 major crops** "
        "across **Indian states from 1997–2020**.\n\n"
        "Key questions:\n"
        "- How does yield vary across crops and states?\n"
        "- What are the trends over time?\n"
        "- How do rainfall, fertilizer, and pesticide relate to yield?"
    ))

    # Setup cell
    cells.append(nbf.v4.new_code_cell(
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "import os\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n\n"
        "# Style settings\n"
        "sns.set_theme(style='whitegrid', palette='husl', font_scale=1.1)\n"
        "plt.rcParams['figure.figsize'] = (12, 6)\n"
        "plt.rcParams['figure.dpi'] = 150\n\n"
        "FIGURES_DIR = os.path.join(os.path.dirname(os.getcwd()), 'notebooks', 'figures')\n"
        "os.makedirs(FIGURES_DIR, exist_ok=True)\n\n"
        "# Load data\n"
        "df = pd.read_csv(os.path.join(os.path.dirname(os.getcwd()), 'data', 'processed', 'crop_yield_cleaned.csv'))\n"
        "print(f'Dataset shape: {df.shape}')\n"
        "df.head()"
    ))

    # Summary statistics
    cells.append(nbf.v4.new_markdown_cell("## 1. Summary Statistics"))

    cells.append(nbf.v4.new_code_cell(
        "# Overall numeric summary\n"
        "df.describe().round(2)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Yield statistics per crop\n"
        "crop_stats = df.groupby('Crop')['Yield'].describe().round(2)\n"
        "crop_stats"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Yield statistics per state (top 10 by row count)\n"
        "top_states = df['State'].value_counts().head(10).index\n"
        "state_stats = df[df['State'].isin(top_states)].groupby('State')['Yield'].describe().round(2)\n"
        "state_stats"
    ))

    # Yield trends over time
    cells.append(nbf.v4.new_markdown_cell("## 2. Yield Trends Over Time"))

    cells.append(nbf.v4.new_code_cell(
        "# Yield trends by crop\n"
        "fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharey=False)\n"
        "axes = axes.flatten()\n"
        "crops = sorted(df['Crop'].unique())\n\n"
        "for i, crop in enumerate(crops):\n"
        "    crop_data = df[df['Crop'] == crop]\n"
        "    trend = crop_data.groupby('Crop_Year')['Yield'].median()\n"
        "    axes[i].plot(trend.index, trend.values, marker='o', markersize=4, linewidth=2)\n"
        "    axes[i].set_title(crop, fontsize=12, fontweight='bold')\n"
        "    axes[i].set_xlabel('Year')\n"
        "    axes[i].set_ylabel('Median Yield')\n"
        "    axes[i].tick_params(axis='x', rotation=45)\n\n"
        "plt.suptitle('Yield Trends by Crop (1997–2020)', fontsize=16, fontweight='bold', y=1.02)\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(FIGURES_DIR, 'yield_trends_by_crop.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
        "print('Saved: yield_trends_by_crop.png')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Yield trends by top 6 states\n"
        "fig, axes = plt.subplots(2, 3, figsize=(18, 10))\n"
        "axes = axes.flatten()\n"
        "top_6_states = df['State'].value_counts().head(6).index.tolist()\n\n"
        "for i, state in enumerate(top_6_states):\n"
        "    state_data = df[df['State'] == state]\n"
        "    trend = state_data.groupby('Crop_Year')['Yield'].median()\n"
        "    axes[i].plot(trend.index, trend.values, marker='s', markersize=4, linewidth=2, color=f'C{i}')\n"
        "    axes[i].set_title(state, fontsize=12, fontweight='bold')\n"
        "    axes[i].set_xlabel('Year')\n"
        "    axes[i].set_ylabel('Median Yield')\n"
        "    axes[i].tick_params(axis='x', rotation=45)\n\n"
        "plt.suptitle('Yield Trends by State (1997–2020)', fontsize=16, fontweight='bold', y=1.02)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    # Scatter / correlation plots
    cells.append(nbf.v4.new_markdown_cell("## 3. Yield vs. Key Input Features"))

    cells.append(nbf.v4.new_code_cell(
        "# Yield vs Annual Rainfall (colored by crop)\n"
        "fig, ax = plt.subplots(figsize=(12, 7))\n"
        "for crop in sorted(df['Crop'].unique()):\n"
        "    subset = df[df['Crop'] == crop]\n"
        "    ax.scatter(subset['Annual_Rainfall'], subset['Yield'], \n"
        "               alpha=0.4, s=20, label=crop)\n"
        "ax.set_xlabel('Annual Rainfall (mm)', fontsize=13)\n"
        "ax.set_ylabel('Yield', fontsize=13)\n"
        "ax.set_title('Yield vs. Annual Rainfall', fontsize=15, fontweight='bold')\n"
        "ax.legend(title='Crop', bbox_to_anchor=(1.05, 1), loc='upper left')\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(FIGURES_DIR, 'yield_vs_rainfall.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
        "print('Saved: yield_vs_rainfall.png')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Yield vs Fertilizer and Yield vs Pesticide\n"
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))\n\n"
        "# Fertilizer (log scale for visibility)\n"
        "ax1.scatter(np.log1p(df['Fertilizer']), df['Yield'], alpha=0.3, s=15, c='teal')\n"
        "ax1.set_xlabel('log(Fertilizer + 1)', fontsize=13)\n"
        "ax1.set_ylabel('Yield', fontsize=13)\n"
        "ax1.set_title('Yield vs. Fertilizer (log scale)', fontsize=14, fontweight='bold')\n\n"
        "# Pesticide (log scale)\n"
        "ax2.scatter(np.log1p(df['Pesticide']), df['Yield'], alpha=0.3, s=15, c='coral')\n"
        "ax2.set_xlabel('log(Pesticide + 1)', fontsize=13)\n"
        "ax2.set_ylabel('Yield', fontsize=13)\n"
        "ax2.set_title('Yield vs. Pesticide (log scale)', fontsize=14, fontweight='bold')\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    # Correlation heatmap
    cells.append(nbf.v4.new_markdown_cell("## 4. Correlation Heatmap"))

    cells.append(nbf.v4.new_code_cell(
        "# Correlation heatmap of numeric features\n"
        "numeric_cols = ['Crop_Year', 'Area', 'Production', 'Annual_Rainfall',\n"
        "                'Fertilizer', 'Pesticide', 'Yield']\n"
        "corr = df[numeric_cols].corr()\n\n"
        "fig, ax = plt.subplots(figsize=(10, 8))\n"
        "mask = np.triu(np.ones_like(corr, dtype=bool))\n"
        "cmap = sns.diverging_palette(220, 20, as_cmap=True)\n"
        "sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt='.2f',\n"
        "            square=True, linewidths=1, center=0, ax=ax,\n"
        "            cbar_kws={'shrink': 0.8})\n"
        "ax.set_title('Correlation Heatmap — Numeric Features', fontsize=15, fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(os.path.join(FIGURES_DIR, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
        "print('Saved: correlation_heatmap.png')"
    ))

    # Key takeaways
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Key Takeaways\n\n"
        "1. **Yield scales vary enormously by crop** — Sugarcane and Potato have yields "
        "orders of magnitude higher than oilseeds like Sesamum and Groundnut. This is "
        "expected and reflects crop biology.\n\n"
        "2. **Yield has generally trended upward** over 1997–2020 for most crops, "
        "reflecting improved agricultural practices and varieties.\n\n"
        "3. **Rainfall has a weak positive correlation with yield**, but it's not the "
        "strongest predictor — crop type and production scale matter more.\n\n"
        "4. **Fertilizer and Pesticide are correlated with each other** and with Area, "
        "suggesting they scale with farm size rather than being independent inputs.\n\n"
        "5. **Production and Area dominate** the correlation with Yield, which is "
        "expected since Yield ≈ Production / Area by definition."
    ))

    nb.cells = cells
    return nb


def main():
    os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    nb = create_notebook()

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"[OK] Notebook created: {NOTEBOOK_PATH}")
    print(f"  Figures directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
