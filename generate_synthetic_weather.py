import pandas as pd


print("Loading data...")
try:
    banana = pd.read_csv("banana.csv")
    weather = pd.read_csv("clean_weather.csv")
except FileNotFoundError as e:
    print(f"Error loading files: {e}")
    exit(1)

# Get target dates from banana.csv
print("Extracting target dates from banana.csv...")
try:
    # banana.csv dates are DD-MM-YYYY (e.g., 01-01-2023)
    target_dates = pd.to_datetime(banana["Date"], format="%d-%m-%Y").dt.date.unique()
    print(f"Found {len(target_dates)} unique dates in banana.csv starting from {min(target_dates)}")
except Exception as e:
    print(f"Error parsing banana dates: {e}")
    exit(1)

# Prepare columns directly
weather_cols = [col for col in weather.columns if col != 'Date']

new_rows = []
print("Generating synthetic weather data...")
for date in target_dates:
    # Randomly sample one row from existing weather data
    # We use replace=True in sample just in case, though we only take 1
    sample = weather.sample(n=1).iloc[0]
    
    row_data = sample[weather_cols].to_dict()
    row_data['Date'] = date
    new_rows.append(row_data)

# Create DataFrame
new_weather = pd.DataFrame(new_rows)

# Ensure Date is the first column
cols = ['Date'] + weather_cols
new_weather = new_weather[cols]

output_file = "clean_weather_jan.csv"
new_weather.to_csv(output_file, index=False)
print(f"✅ Successfully created {output_file} with {len(new_weather)} rows.")
print("Sample rows:")
print(new_weather.head())
