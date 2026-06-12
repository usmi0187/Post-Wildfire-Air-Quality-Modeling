import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================================
# 1️⃣ LOAD DATA
# ==========================================================
base_path = r"E:\Wildfire All Data"

main_df = pd.read_excel(base_path + r"\ML ready dataset.xlsx")
xls = pd.ExcelFile(base_path + r"\Figures\Actual_vs_Predicted.xlsx")

main_df["Date"] = pd.to_datetime(main_df["Date"])
main_df["Wildfire_Event"] = main_df["Wildfire_Event"].str.lower().map({"yes":1,"no":0})

# load all models
data = {}
for sheet in xls.sheet_names:
    df = pd.read_excel(xls, sheet_name=sheet)
    df["Date"] = pd.to_datetime(df["Date"])
    data[sheet] = df

# observed
date = data[xls.sheet_names[0]]["Date"]
actual = data[xls.sheet_names[0]]["Actual"]

# ==========================================================
# 2️⃣ IMPACT CALCULATION
# ==========================================================
df_merge = main_df.merge(data[xls.sheet_names[0]][["Date","Actual"]], on="Date", how="inner")

wf = df_merge[df_merge["Wildfire_Event"]==1]["PM2.5"]
nwf = df_merge[df_merge["Wildfire_Event"]==0]["PM2.5"]

wf_mean = wf.mean()
nwf_mean = nwf.mean()
impact = ((wf_mean - nwf_mean)/nwf_mean)*100

threshold = df_merge["PM2.5"].quantile(0.90)
extreme_wf_days = df_merge[(df_merge["PM2.5"]>=threshold) &
                          (df_merge["Wildfire_Event"]==1)]

# ==========================================================
# 3️⃣ OUTPUT FOLDER
# ==========================================================
out_folder = os.path.join(base_path, "Figures", "Final_Output")
os.makedirs(out_folder, exist_ok=True)

# ==========================================================
# 4️⃣ 🎨 COLOR MAP
# ==========================================================
color_map = {
    "RandomForest": "red",
    "XGBoost": "blue",
    "LightGBM": "green",
    "PSO_RF": "purple",
    "PSO_XGB": "cyan",
    "PSO_LGBM": "orange"
}

markers = ['o','s','^','D','x','*']

# ==========================================================
# 5️⃣ 🔍 FIND PEAK FOR ZOOM
# ==========================================================
peak_idx = actual.idxmax()

window = 20
start = max(0, peak_idx - window)
end   = min(len(actual), peak_idx + window)

# ==========================================================
# 6️⃣ 📊 MAIN + ZOOM FIGURE
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,5), sharey=True)

# ---------------- LEFT: FULL ----------------
ax1.plot(date, actual,
         color="black",
         linewidth=0.5,
         label="Observed")

for i, sheet in enumerate(xls.sheet_names):
    ax1.plot(data[sheet]["Date"],
             data[sheet]["Predicted"],
             linestyle="--",
             linewidth=0.6,
             color=color_map.get(sheet, "gray"))

ax1.set_title("Full Time Series")
ax1.set_xlabel("Date")
ax1.set_ylabel("PM2.5 (µg/m³)")




# highlight zoom region
ax1.axvspan(date.iloc[start],
            date.iloc[end],
            color="gray",
            alpha=0.2)

# ---------------- RIGHT: ZOOM ----------------
ax2.plot(date.iloc[start:end], actual.iloc[start:end],
         color="black",
         linewidth=1.5)

for i, sheet in enumerate(xls.sheet_names):
    ax2.plot(data[sheet]["Date"].iloc[start:end],
             data[sheet]["Predicted"].iloc[start:end],
             linestyle="--",
             linewidth=1.2,
             color=color_map.get(sheet, "gray"))

ax2.set_title("Zoomed Peak")
ax2.set_xlabel("Date")

# ==========================================================
# FINAL TOUCH
# ==========================================================
plt.tight_layout()

fig_path = os.path.join(out_folder, "Final_Main_with_Zoom.png")
plt.savefig(fig_path, dpi=600)

plt.show()

# ==========================================================
# 7️⃣ SAVE IMPACT RESULTS
# ==========================================================
summary = pd.DataFrame({
    "Wildfire_Mean":[wf_mean],
    "Non_Wildfire_Mean":[nwf_mean],
    "Impact_%":[impact],
    "Extreme_Wildfire_Days":[len(extreme_wf_days)]
})

excel_path = os.path.join(out_folder, "Impact_Results.xlsx")
summary.to_excel(excel_path, index=False)

# ==========================================================
# 8️⃣ PRINT RESULTS
# ==========================================================
print("\n========== FINAL RESULTS ==========")
print("Wildfire_Mean =", round(wf_mean,8))
print("Non_Wildfire_Mean =", round(nwf_mean,8))
print("Impact_% =", round(impact,8))
print("Extreme_Wildfire_Days =", len(extreme_wf_days))

print("\n📊 Figure saved at:", fig_path)
print("📄 Excel saved at:", excel_path)
