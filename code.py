# ==========================================================
# CODSOFT DATA ANALYTICS INTERNSHIP
# TASK 2 : Exploratory Data Analysis (EDA)
# Dataset : Titanic - Machine Learning from Disaster
# ==========================================================

# Import Libraries
import sys

try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError as e:
    missing = str(e).split(" ")[-1].strip("'")
    print(f"Required library not found: {missing}. Please install it, e.g. pip install pandas numpy matplotlib seaborn")
    sys.exit(1)

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

df = pd.read_csv(
    r"C:\Users\suman\CODSOFT_EXPLORATORY-DATA-ANALYSIS-EDA-\Titanic - Machine Learning from Disaster.csv"
)

print("=" * 60)
print("First Five Rows")
print("=" * 60)

print(df.head())

# ----------------------------------------------------------
# Dataset Information
# ----------------------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types")
print(df.dtypes)

# ----------------------------------------------------------
# Descriptive Statistics
# ----------------------------------------------------------

print("\nDescriptive Statistics")
print(df.describe(include="all"))

# ----------------------------------------------------------
# Missing Values
# ----------------------------------------------------------

print("\nMissing Values")
print(df.isnull().sum())

# ----------------------------------------------------------
# Survival Count
# ----------------------------------------------------------

plt.figure(figsize=(6,4))

sns.countplot(x="Survived", data=df)

plt.title("Survival Count")

plt.savefig("survival_count.png")

plt.show()

# ----------------------------------------------------------
# Gender vs Survival
# ----------------------------------------------------------

if {"Sex", "Survived"}.issubset(df.columns):
    plt.figure(figsize=(6,4))
    sns.countplot(x="Sex", hue="Survived", data=df)
    plt.title("Gender vs Survival")
    plt.show()
else:
    print("\nSkipping Gender vs Survival plot: required columns are not available in this dataset.")

# ----------------------------------------------------------
# Passenger Class vs Survival
# ----------------------------------------------------------

if {"Pclass", "Survived"}.issubset(df.columns):
    plt.figure(figsize=(6,4))
    sns.countplot(x="Pclass", hue="Survived", data=df)
    plt.title("Passenger Class vs Survival")
    plt.show()
else:
    print("\nSkipping Passenger Class vs Survival plot: required columns are not available in this dataset.")

# ----------------------------------------------------------
# Age Distribution
# ----------------------------------------------------------

if "Age" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x="Age", bins=30, kde=True)
    plt.title("Age Distribution")
    plt.savefig("age_distribution.png")
    plt.show()
else:
    print("\nSkipping Age Distribution plot: column 'Age' is not available in this dataset.")

# ----------------------------------------------------------
# Fare Distribution
# ----------------------------------------------------------

if "Fare" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x="Fare", bins=30, kde=True)
    plt.title("Fare Distribution")
    plt.show()
else:
    print("\nSkipping Fare Distribution plot: column 'Fare' is not available in this dataset.")

# ----------------------------------------------------------
# Boxplot (Outlier Detection)
# ----------------------------------------------------------

if "Fare" in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x="Fare", data=df)
    plt.title("Fare Outliers")
    plt.savefig("boxplot_fare.png")
    plt.show()
else:
    print("\nSkipping Fare Outlier plot: column 'Fare' is not available in this dataset.")

# ----------------------------------------------------------
# Correlation Heatmap
# ----------------------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

if numeric_df.shape[1] > 1:
    plt.figure(figsize=(10,8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        linewidths=0.5
    )
    plt.title("Correlation Heatmap")
    plt.savefig("correlation_heatmap.png")
    plt.show()
else:
    print("\nSkipping Correlation Heatmap: not enough numeric columns are available.")

# ----------------------------------------------------------
# Pairplot
# ----------------------------------------------------------

pairplot_columns = ["Survived", "Pclass", "Age", "Fare"]
missing_pairplot_columns = [col for col in pairplot_columns if col not in df.columns]

if not missing_pairplot_columns:
    sns.pairplot(df[pairplot_columns])
    plt.savefig("pairplot.png")
    plt.show()
else:
    print(f"\nSkipping Pairplot: missing columns {missing_pairplot_columns}")

# ----------------------------------------------------------
# Business Questions
# ----------------------------------------------------------

print("\n========== BUSINESS INSIGHTS ==========")

if "Age" in df.columns:
    print("\nAverage Age")
    print(df["Age"].mean())
else:
    print("\nAverage Age unavailable: column 'Age' is not present in this dataset.")

if "Fare" in df.columns:
    print("\nAverage Fare")
    print(df["Fare"].mean())
else:
    print("\nAverage Fare unavailable: column 'Fare' is not present in this dataset.")

print("\nSurvival Rate")
print(df["Survived"].value_counts())

if {"Sex", "Survived"}.issubset(df.columns):
    print("\nSurvival by Gender")
    print(pd.crosstab(df["Sex"], df["Survived"]))
else:
    print("\nSurvival by Gender unavailable: required columns are not present in this dataset.")

if {"Pclass", "Survived"}.issubset(df.columns):
    print("\nSurvival by Passenger Class")
    print(pd.crosstab(df["Pclass"], df["Survived"]))
else:
    print("\nSurvival by Passenger Class unavailable: required columns are not present in this dataset.")

if "Age" in df.columns:
    print("\nChildren (<16 years)")
    children = df[df["Age"] < 16]
    print(children["Survived"].value_counts())
else:
    print("\nChildren analysis unavailable: column 'Age' is not present in this dataset.")

print("\n========== END OF ANALYSIS ==========")