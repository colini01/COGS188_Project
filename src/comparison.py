import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import adjustText
from config import RESULTS_DIR

CSV_PATH = RESULTS_DIR / "experiments" / "metrics.csv"
OUT_DIR = RESULTS_DIR / "comparisons"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_experiment_data():
    df = pd.read_csv(CSV_PATH)
    
    # Clean up all column names (strips spaces, normalizes header)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns[0] != "Method":
        df = df.rename(columns={df.columns[0]: "Method"})

    # Drop unnormalized scores
    df = df.drop_duplicates(subset=["Method", "seed"], keep="last").copy()
    
    # Rename the rest of the columns to match the plotting code
    df = df.rename(columns={
        "catch_rate": "Catch Rate",
        "exp_catch_rate": "Expected Catch Rate",
        "spread": "Entropy (S)"
    })
    
    # Clean up method names for the plot labels
    def clean_name(name):
        if "_" in name:
            alg, expl = name.split("_", 1)
            return f"{alg.upper()} ({expl})"
        else:
            return f"{name.capitalize()} Baseline"
            
    df["Method"] = df["Method"].apply(clean_name)
    
    # Add the Category column for grouping
    df["Category"] = df["Method"].apply(lambda x: "Baseline" if "Baseline" in x else "Learner")
    
    return df

# Aggregates the data by Method to create a summary table.
def build_table(df):
    summary = df.groupby(["Category", "Method"]).agg(
        Catch_Mean=("Catch Rate", "mean"),
        Catch_Std=("Catch Rate", "std"),
        ExpCatch_Mean=("Expected Catch Rate", "mean"),
        Spread_Score_S=("Entropy (S)", "mean")
    ).reset_index()
    
    # Sort: Learners at the top, Baselines at the bottom
    summary["is_baseline"] = summary["Category"] == "Baseline"
    summary = summary.sort_values(by=["is_baseline", "Catch_Mean"], ascending=[True, False])
    summary = summary.drop(columns=["is_baseline"])
    
    # Format numbers to 3 decimal places for the table
    display_df = summary.copy()
    display_df["Catch_Mean"] = display_df["Catch_Mean"].map("{:.3f}".format)
    display_df["Catch_Std"] = display_df["Catch_Std"].map("±{:.3f}".format)
    display_df["ExpCatch_Mean"] = display_df["ExpCatch_Mean"].map("{:.3f}".format)
    display_df["Spread_Score_S"] = display_df["Spread_Score_S"].map("{:.3f}".format)
    
    # Rename columns to be easily readable
    display_df.columns = ["Category", "Method", "Catch Rate", "Std Dev", "Expected Catch", "Spread (S)"]
    
    # Save to CSV (using the unformatted raw numbers)
    summary.to_csv(OUT_DIR / "method_comparison_table.csv", index=False)
    
    # Generate image of table
    fig, ax = plt.subplots(figsize=(12, 8)) 
    ax.axis('tight')
    ax.axis('off')
    
    # Draw the table
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc='center',
        loc='center'
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    
    # Scale the table
    table.scale(1, 2.5) 
    
    # Adjust Column Widths & Alignment
    for (row, col), cell in table.get_celld().items():
        # Make the "Method" column (index 1) wider, and left-align it
        if col == 1:
            cell.set_width(0.25)
            cell.set_text_props(ha='left') 
            cell.set_text_props(x=0.05) # Add padding
        else:
            cell.set_width(0.15)
            
        # Color the header row
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#40466e')
        elif display_df.iloc[row-1]["Category"] == "Baseline":
            cell.set_facecolor('#f2f2f2')
            
    plt.title("Model Performance Comparison", fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "table_image.png", dpi=300, bbox_inches='tight')
    plt.close()

def _base_bar_plot(df, metric_col, title, ylabel, palette, filename, baseline_line=True):
    order = df.groupby("Method")[metric_col].mean().sort_values(ascending=False).index
    
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=df, x="Method", y=metric_col, order=order,
        capsize=0.1, errorbar="sd", palette=palette
    )
    
    if baseline_line:
        baseline_avg = df[df["Category"] == "Baseline"][metric_col].mean()
        plt.axhline(baseline_avg, color='red', linestyle='--', alpha=0.7, label='Baseline Avg')
        plt.legend(loc='upper right')

    plt.title(title, fontsize=14)
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel("")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    y_min, y_max = plt.ylim()
    plt.ylim(0, y_max * 1.1) 
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=300)
    plt.close()

def plot_catch_rate(df):
    _base_bar_plot(df, "Catch Rate", "Actual Catch Rate (Stochastic)", 
                   "Average Catch Rate", "viridis", "plot_1_catch_rate.png")

def plot_exp_catch_rate(df):
    _base_bar_plot(df, "Expected Catch Rate", "Expected Catch Rate (Deterministic)", 
                   "Expected Catch Rate", "magma", "plot_2_exp_catch_rate.png")

def plot_entropy(df):
    _base_bar_plot(df, "Entropy (S)", "Patrol Spread (Entropy S)", 
                   "Spread Score S (0=Camping, 1=Uniformly Spread)", "crest", 
                   "plot_3_entropy.png")

def plot_scatter(df):
    plt.figure(figsize=(10, 7))
    max_catch = df["Catch Rate"].max()
    
    # Extract the Algorithm name to use for the shapes
    # e.g., "QLEARNING (egreedy)" -> "QLEARNING"
    df["Algorithm"] = df["Method"].apply(
        lambda x: x.split(" ")[0] if "(" in x else "Baseline"
    )
    
    # Keep the colors based on Category (Learner = Blue, Baseline = Orange)
    palette = {"Learner": "tab:blue", "Baseline": "tab:orange"}
    
    # Set up custom markers for the shapes
    markers = {
        "QLEARNING": "o",   # Circle
        "SARSA": "s",       # Square
        "MC": "^",          # Triangle
        "Baseline": "X"     # X shape
    }
    
    # Plot
    ax = sns.scatterplot(
        data=df, x="Entropy (S)", y="Catch Rate", 
        hue="Category",       # Color by Category
        style="Algorithm",    # Shape by Algorithm
        markers=markers,      # Apply custom markers
        s=150, alpha=0.8, 
        palette=palette
    )
    
    # Create a list to hold the text objects
    texts = []
    for i in range(df.shape[0]):
        # Only annotate the first seed for each method
        if i == df[df["Method"] == df["Method"].iloc[i]].index[0]:
            t = plt.text(
                df["Entropy (S)"].iloc[i], 
                df["Catch Rate"].iloc[i], 
                df["Method"].iloc[i], fontsize=9, fontweight='bold'
            )
            texts.append(t)
            
    # Push the texts apart
    adjustText.adjust_text(
        texts, 
        arrowprops=dict(arrowstyle="-", color='gray', lw=0.5),
        expand=(1.2, 1.5)
    )
        
    plt.title("Patrol Spread (S) vs. Catch Rate", fontsize=14)
    plt.xlabel("Spread Score S (1.0 = perfectly spread out)", fontsize=12)
    plt.ylabel("Actual Catch Rate", fontsize=12)
    
    # Zoom in
    plt.xlim(0.35, 0.80) 
    plt.ylim(0.08, max_catch * 1.1)
    
    plt.grid(True, linestyle="--", alpha=0.6)
    
    # Move legend outside the plot area
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_4_scatter.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    print("Loading experiment data from CSV...")
    df = load_experiment_data()
    
    # Print and save the table
    summary = build_table(df) 
    
    # Generate the 3 individual bar charts
    print("Generating Plot 1: Actual Catch Rate...")
    plot_catch_rate(df)
    
    print("Generating Plot 2: Expected Catch Rate...")
    plot_exp_catch_rate(df)
    
    print("Generating Plot 3: Entropy (Patrol Spread)...")
    plot_entropy(df)
    
    # Generate the scatter plot
    print("Generating Plot 4: Scatter Plot...")
    plot_scatter(df)
    
    print(f"\nAll tables and 4 plots saved to: {OUT_DIR}")