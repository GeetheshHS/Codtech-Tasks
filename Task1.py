import dask.dataframe as dd
import matplotlib.pyplot as plt

# Load dataset
df = dd.read_csv("data.csv")

print("Columns:", df.columns)
print(df.head())

# Clean data
df = df.dropna()

#Analysis 1: Drugs per therapeutic group
group_counts = df.groupby("therapeutic_group").size().compute()
print("\nDrugs per Therapeutic Group:\n", group_counts)

#Analysis 2: Drug type distribution
drug_type_counts = df.groupby("drug_type").size().compute()
print("\nDrug Type Distribution:\n", drug_type_counts)

#Analysis 3: Dosage form distribution
dosage_counts = df.groupby("dosage_form").size().compute()
print("\nDosage Form Distribution:\n", dosage_counts)

#Analysis 4: Combination vs Single drugs
combination = df.groupby("is_combination_drug").size().compute()
print("\nCombination vs Single Drugs:\n", combination)

#Visualization
group_counts.plot(kind='bar')
plt.title("Drugs per Therapeutic Group")
plt.xlabel("Therapeutic Group")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()