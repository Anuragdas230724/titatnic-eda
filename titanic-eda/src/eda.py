"""
Titanic Survival EDA
Author: Anurag Das
Description: Exploratory Data Analysis on the Titanic dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# Settings
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 13, "axes.titleweight": "bold"})
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load Data
def load_data():
    df = sns.load_dataset("titanic")
    print(f"✅  Loaded dataset  →  {df.shape[0]} rows × {df.shape[1]} columns")
    return df

# 2. Clean Data
def clean_data(df):
    df["age"] = df.groupby("pclass")["age"].transform(lambda x: x.fillna(x.median()))
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    drop_cols = [c for c in ["deck", "embark_town", "alive", "adult_male", "who", "class"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["age_group"] = pd.cut(df["age"], bins=[0, 12, 18, 35, 60, 100],
                              labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])
    print(f"✅  Cleaned data   →  Missing values: {df.isnull().sum().sum()}")
    return df

# 3. Summary Stats
def print_summary(df):
    print(f"\n  Overall survival rate : {df['survived'].mean()*100:.1f}%")
    print("\n── Survival by Gender ─────────────────────")
    print(df.groupby("sex")["survived"].mean().apply(lambda x: f"{x*100:.1f}%"))
    print("\n── Survival by Pclass ─────────────────────")
    print(df.groupby("pclass")["survived"].mean().apply(lambda x: f"{x*100:.1f}%"))

# 4. Visualizations
def plot_survival_by_class_and_sex(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Titanic — Survival Analysis", fontsize=15, fontweight="bold")
    surv_class = df.groupby("pclass")["survived"].mean().reset_index()
    sns.barplot(data=surv_class, x="pclass", y="survived", hue="pclass", ax=axes[0], palette="Blues_d", legend=False)
    axes[0].set_title("Survival Rate by Passenger Class")
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    surv_sex = df.groupby("sex")["survived"].mean().reset_index()
    sns.barplot(data=surv_sex, x="sex", y="survived", hue="sex", ax=axes[1], palette=["#e07b7b", "#7baee0"], legend=False)
    axes[1].set_title("Survival Rate by Sex")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "survival_class_sex.png"), bbox_inches="tight")
    print("  💾  Saved → survival_class_sex.png")
    plt.close()

def plot_age_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Age & Family Size Analysis", fontsize=15, fontweight="bold")
    for survived, label, color in [(0, "Did Not Survive", "#e07b7b"), (1, "Survived", "#7bcfa0")]:
        axes[0].hist(df[df["survived"] == survived]["age"].dropna(),
                     bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[0].set_title("Age Distribution by Survival")
    axes[0].set_xlabel("Age")
    axes[0].legend()
    surv_age = df.groupby("age_group", observed=True)["survived"].mean().reset_index()
    sns.barplot(data=surv_age, x="age_group", y="survived", hue="age_group", ax=axes[1], palette="YlOrRd_r", legend=False)
    axes[1].set_title("Survival Rate by Age Group")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"), bbox_inches="tight")
    print("  💾  Saved → age_distribution.png")
    plt.close()

def plot_fare_heatmap(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Fare & Correlation Insights", fontsize=15, fontweight="bold")
    sns.boxplot(data=df, x="pclass", y="fare", hue="survived",
                ax=axes[0], palette={0: "#e07b7b", 1: "#7bcfa0"})
    axes[0].set_title("Fare Distribution by Class & Survival")
    axes[0].legend(title="Survived", labels=["No", "Yes"])
    num_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[1], linewidths=0.5, vmin=-1, vmax=1)
    axes[1].set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fare_correlation.png"), bbox_inches="tight")
    print("  💾  Saved → fare_correlation.png")
    plt.close()

# 5. Key Insights
def print_insights(df):
    print("\n── Key Insights ────────────────────────────────────────────")
    print(f"  • Women survival: {df[df['sex']=='female']['survived'].mean()*100:.0f}% vs Men: {df[df['sex']=='male']['survived'].mean()*100:.0f}%")
    print(f"  • 1st class: {df[df['pclass']==1]['survived'].mean()*100:.0f}% vs 3rd class: {df[df['pclass']==3]['survived'].mean()*100:.0f}%")
    print(f"  • Children survival: {df[df['age_group']=='Child']['survived'].mean()*100:.0f}%")
    print(f"  • Solo travelers: {df[df['is_alone']==1]['survived'].mean()*100:.0f}% vs With family: {df[df['is_alone']==0]['survived'].mean()*100:.0f}%")

# Main
if __name__ == "__main__":
    print("\n🚢  Titanic EDA — Starting...\n")
    df = load_data()
    df = clean_data(df)
    print_summary(df)
    print("\n📊  Generating plots...")
    plot_survival_by_class_and_sex(df)
    plot_age_distribution(df)
    plot_fare_heatmap(df)
    print_insights(df)
    print("\n✅  All done! Check the outputs folder.\n")