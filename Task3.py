import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data.csv")

st.title("Pharmaceutical Data Dashboard")

# Show dataset
if st.checkbox("Show Dataset"):
    st.write(df.head())

# 1. Therapeutic Group Distribution
st.subheader("Drugs per Therapeutic Group")

group_counts = df["therapeutic_group"].value_counts()

fig1, ax1 = plt.subplots()
group_counts.plot(kind='bar', ax=ax1)
plt.xticks(rotation=45)

st.pyplot(fig1)

# 2. Drug Type Distribution
st.subheader("Drug Type Distribution")

drug_type = df["drug_type"].value_counts()

fig2, ax2 = plt.subplots()
drug_type.plot(kind='pie', autopct='%1.1f%%', ax=ax2)

st.pyplot(fig2)

# 3. Dosage Form Distribution
st.subheader("Dosage Form Distribution")

dosage = df["dosage_form"].value_counts()

fig3, ax3 = plt.subplots()
dosage.plot(kind='bar', ax=ax3)

st.pyplot(fig3)

# 4. Combination vs Single Drugs
st.subheader("Combination vs Single Drugs")

combo = df["is_combination_drug"].value_counts()

fig4, ax4 = plt.subplots()
combo.plot(kind='pie', autopct='%1.1f%%', ax=ax4)

st.pyplot(fig4)