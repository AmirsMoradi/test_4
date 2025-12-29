import pandas as pd
import os

folder_path = "C://Users/Amir_moradi/Desktop/Water and Sewage/data"

files = sorted([f for f in os.listdir(folder_path) if f.endswith(".xlsx")])

all_data = []

month_map = {
    'JANUARY': '01', 'FEBRURY': '02', 'FEBRUARY': '02', 'MARCH': '03',
    'APRIL': '04', 'MAY': '05', 'JUNE': '06', 'JULY': '07', 'AUGUST': '08',
    'SEPTEMBER': '09', 'OCTOBER': '10', 'NOVEMBER': '11', 'DESEMBER': '12', 'DECEMBER': '12'
}

for file in files:
    year = file.split('.')[0]
    file_path = os.path.join(folder_path, file)
    xls = pd.ExcelFile(file_path)

    for sheet in xls.sheet_names:
        try:
            df = pd.read_excel(file_path, sheet_name=sheet)
            df['year'] = int(year)
            df['month_raw'] = sheet
            df['month'] = month_map.get(sheet.strip().upper(), sheet)
            all_data.append(df)
        except Exception as e:
            print(f"❌ خطا در خواندن {sheet} از {file}: {e}")

combined_df = pd.concat(all_data, ignore_index=True)

combined_df.columns = [col.strip().lower().replace(" ", "_") for col in combined_df.columns]

combined_df.to_csv("combined_wwt_data.csv", index=False, encoding='utf-8-sig')

print("✅ داده‌ها با موفقیت ترکیب و ذخیره شدند.")
print(combined_df.columns.unique())
