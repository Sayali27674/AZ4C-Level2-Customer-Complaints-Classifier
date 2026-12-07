
import pandas as pd

df = pd.read_csv("data/reviews.csv")

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST 10 REVIEWS")
print(df.head(10).to_string(index=False))

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nLABELLED REVIEWS")
print(df["theme"].notna().sum())

print("\nUNLABELLED REVIEWS")
print(df["theme"].isna().sum())

print("\nTHEME DISTRIBUTION")
print(df["theme"].value_counts(dropna=False))

print("\nSENTIMENT DISTRIBUTION")
print(df["sentiment"].value_counts(dropna=False))

print("\nDATE RANGE")
print(df["date"].min(), "to", df["date"].max())
