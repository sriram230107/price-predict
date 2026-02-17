import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1️⃣ Load the Excel file
file_path = "/mnt/data/3fda4c8f-0f11-447a-bbdc-e425f2c8d403.xlsx"
df = pd.read_excel(file_path)

# 2️⃣ Remove duplicate rows
df = df.drop_duplicates()

# 3️⃣ Separate columns by type
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

# 4️⃣ Fill missing values
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].mean())  # Numerical: fill with mean

for col in categorical_cols:
    df[col] = df[col].fillna('Unknown')       # Categorical: fill with 'Unknown'

# 5️⃣ One-Hot Encode categorical columns
if categorical_cols:
    encoder = OneHotEncoder(sparse=False)
    encoded_array = encoder.fit_transform(df[categorical_cols])
    encoded_cols = encoder.get_feature_names_out(categorical_cols)
    df_encoded = pd.DataFrame(encoded_array, columns=encoded_cols)
    
    # Drop original categorical columns and add encoded ones
    df = pd.concat([df.drop(categorical_cols, axis=1), df_encoded], axis=1)

# 6️⃣ Scale numerical columns
if numerical_cols:
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[numerical_cols]), columns=[f"{col}_scaled" for col in numerical_cols])
    
    # Drop original numerical columns and add scaled ones
    df = pd.concat([df.drop(numerical_cols, axis=1), df_scaled], axis=1)

# ✅ 7️⃣ Final cleaned dataframe
print("Cleaned Dataframe Preview:")
print(df.head())

# Optional: save to new Excel or CSV
df.to_excel("/mnt/data/cleaned_data.xlsx", index=False)
print("Cleaned data saved as cleaned_data.xlsx")
