# ==========================================================
# CODSOFT DATA ANALYTICS INTERNSHIP
# TASK 2 : Exploratory Data Analysis (EDA)
# Dataset : Titanic - Machine Learning from Disaster
# ==========================================================

# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

plt.figure(figsize=(6,4))

sns.countplot(x="Sex", hue="Survived", data=df)

plt.title("Gender vs Survival")

plt.show()

# ----------------------------------------------------------
# Passenger Class vs Survival
# ----------------------------------------------------------

plt.figure(figsize=(6,4))

sns.countplot(x="Pclass", hue="Survived", data=df)

plt.title("Passenger Class vs Survival")

plt.show()

# ----------------------------------------------------------
# Age Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["Age"], bins=30, kde=True)

plt.title("Age Distribution")

plt.savefig("age_distribution.png")

plt.show()

# ----------------------------------------------------------
# Fare Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["Fare"], bins=30, kde=True)

plt.title("Fare Distribution")

plt.show()

# ----------------------------------------------------------
# Boxplot (Outlier Detection)
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(x=df["Fare"])

plt.title("Fare Outliers")

plt.savefig("boxplot_fare.png")

plt.show()

# ----------------------------------------------------------
# Correlation Heatmap
# ----------------------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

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

# ----------------------------------------------------------
# Pairplot
# ----------------------------------------------------------

sns.pairplot(
    df[["Survived","Pclass","Age","Fare"]]
)

plt.savefig("pairplot.png")

plt.show()

# ----------------------------------------------------------
# Business Questions
# ----------------------------------------------------------

print("\n========== BUSINESS INSIGHTS ==========")

print("\nAverage Age")
print(df["Age"].mean())

print("\nAverage Fare")
print(df["Fare"].mean())

print("\nSurvival Rate")
print(df["Survived"].value_counts())

print("\nSurvival by Gender")
print(pd.crosstab(df["Sex"], df["Survived"]))

print("\nSurvival by Passenger Class")
print(pd.crosstab(df["Pclass"], df["Survived"]))

print("\nChildren (<16 years)")
children = df[df["Age"] < 16]

print(children["Survived"].value_counts())

print("\n========== END OF ANALYSIS ==========")