import pandas as pd

input_path = "combined_wwt_data.csv"

output_path = "cleaned_2_wwt_data.csv"

df = pd.read_csv(input_path)

columns_to_keep = [
    'temp', 'ph', 'cod', 'bod', 'tss',
    'temp_out', 'ph_out', 'cod_out', 'bod_out', 'tss_out',
    'year', 'month'
]
df_clean = df[columns_to_keep].copy()

df_clean.dropna(subset=['temp', 'ph', 'cod', 'bod', 'tss'], inplace=True)

for col in ['temp_out', 'ph_out', 'cod_out', 'bod_out', 'tss_out']:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

df_clean.dropna(subset=['cod_out', 'bod_out', 'tss_out'], inplace=True)

df_clean.to_csv(output_path, index=False)

print(f"✅ داده تمیز شده با موفقیت ذخیره شد به نام: {output_path}")
