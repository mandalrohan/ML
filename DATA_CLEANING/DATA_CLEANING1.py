
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("raw_ecommerce_numeric_dataset.csv")

print("Original Data:")
print(df.head())
print(df.info())
print(df.isnull().sum())

# Data Cleaning
df = df.drop_duplicates()

df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
df["discount_pct"] = df["discount_pct"].fillna(0)

df["unit_price"] = df["unit_price"].abs()

df = df[df["quantity"] <= 100]
df = df[df["discount_pct"] <= 100]

print("\nCleaned Data:")
print(df.head())
print(df.isnull().sum())

# Calculate total sales
df["total_sales"] = df["quantity"] * df["unit_price"] * (1 - df["discount_pct"] / 100)

df.to_csv("cleaned_ecommerce_data.csv", index=False)

# Visualization 1: Customer Age
plt.figure()
plt.hist(df["customer_age"])
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("age_distribution.png")
plt.show()

# Visualization 2: Product Quantity
plt.figure()
plt.bar(df["product_id"].astype(str), df["quantity"])
plt.title("Product Quantity")
plt.xlabel("Product ID")
plt.ylabel("Quantity")
plt.savefig("product_quantity.png")
plt.show()

# Visualization 3: Unit Price
plt.figure()
plt.scatter(df["unit_price"], df["total_sales"])
plt.title("Unit Price vs Total Sales")
plt.xlabel("Unit Price")
plt.ylabel("Total Sales")
plt.savefig("price_vs_sales.png")
plt.show()

# Visualization 4: Payment Method
plt.figure()
df["payment_method_code"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Payment Method Distribution")
plt.ylabel("")
plt.savefig("payment_methods.png")
plt.show()

print("\nData cleaning and visualization completed!")
