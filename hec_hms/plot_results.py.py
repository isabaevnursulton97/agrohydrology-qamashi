import matplotlib.pyplot as plt
import numpy as np

# 1. Final HEC-HMS 4.14 simulation results (Qamashi_CA_Scenarios, Area = 51.8 km²)
scenarios = [
    'S0_Baseline\n(CN 76.45)',
    'S50_CA50\n(CN 75.75)',
    'S100_CA100\n(CN 75.05)',
    'S100_Sens_Terr\n(CN 74.00)'
]

# Design storms: T10 (34.60 mm) and T25 (40.70 mm)
peak_t10 = [6.5, 5.7, 5.0, 4.1]          # m³/s
peak_t25 = [11.7, 10.5, 9.5, 8.0]        # m³/s

vol_t10 = [191.5, 174.9, 159.1, 137.2]   # 1000 m³
vol_t25 = [314.8, 292.6, 271.4, 241.4]   # 1000 m³

# Calculate relative reduction (%) vs. S0_Baseline
def pct_drop(values):
    base = values[0]
    return [0.0] + [((v - base) / base) * 100 for v in values[1:]]

drop_peak_t10 = pct_drop(peak_t10)
drop_peak_t25 = pct_drop(peak_t25)
drop_vol_t10 = pct_drop(vol_t10)
drop_vol_t25 = pct_drop(vol_t25)

# 2. Plot styling
plt.rcParams['font.family'] = 'DejaVu Sans'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), dpi=300)
fig.patch.set_facecolor('white')

x = np.arange(len(scenarios))
width = 0.36

color_t10 = '#2b7a78'  # teal-green (T10)
color_t25 = '#17252a'  # dark slate (T25)

# --- Panel 1: Peak Discharge ---
bars1_t10 = ax1.bar(x - width/2, peak_t10, width, label='T10 (34.6 mm)', color=color_t10, edgecolor='none', zorder=3)
bars1_t25 = ax1.bar(x + width/2, peak_t25, width, label='T25 (40.7 mm)', color=color_t25, edgecolor='none', zorder=3)

ax1.set_title('Peak Discharge', fontsize=12, fontweight='bold', pad=12)
ax1.set_ylabel('Discharge (m³/s)', fontsize=10, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(scenarios, fontsize=9)
ax1.set_ylim(0, 14.5)
ax1.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(frameon=False, fontsize=9)

for i, bar in enumerate(bars1_t10):
    h = bar.get_height()
    txt = f'{h:.1f}' if i == 0 else f'{h:.1f}\n({drop_peak_t10[i]:.1f}%)'
    ax1.text(bar.get_x() + bar.get_width()/2, h + 0.25, txt, ha='center', va='bottom', fontsize=8, color=color_t10, fontweight='bold')

for i, bar in enumerate(bars1_t25):
    h = bar.get_height()
    txt = f'{h:.1f}' if i == 0 else f'{h:.1f}\n({drop_peak_t25[i]:.1f}%)'
    ax1.text(bar.get_x() + bar.get_width()/2, h + 0.25, txt, ha='center', va='bottom', fontsize=8, color=color_t25, fontweight='bold')

# --- Panel 2: Runoff Volume ---
bars2_t10 = ax2.bar(x - width/2, vol_t10, width, label='T10 (34.6 mm)', color=color_t10, edgecolor='none', zorder=3)
bars2_t25 = ax2.bar(x + width/2, vol_t25, width, label='T25 (40.7 mm)', color=color_t25, edgecolor='none', zorder=3)

ax2.set_title('Total Runoff Volume', fontsize=12, fontweight='bold', pad=12)
ax2.set_ylabel('Volume (1000 m³)', fontsize=10, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(scenarios, fontsize=9)
ax2.set_ylim(0, 385)
ax2.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(frameon=False, fontsize=9)

for i, bar in enumerate(bars2_t10):
    h = bar.get_height()
    txt = f'{h:.1f}' if i == 0 else f'{h:.1f}\n({drop_vol_t10[i]:.1f}%)'
    ax2.text(bar.get_x() + bar.get_width()/2, h + 6, txt, ha='center', va='bottom', fontsize=8, color=color_t10, fontweight='bold')

for i, bar in enumerate(bars2_t25):
    h = bar.get_height()
    txt = f'{h:.1f}' if i == 0 else f'{h:.1f}\n({drop_vol_t25[i]:.1f}%)'
    ax2.text(bar.get_x() + bar.get_width()/2, h + 6, txt, ha='center', va='bottom', fontsize=8, color=color_t25, fontweight='bold')

# Overall title and footnote (Limitations)
fig.suptitle('Impact of Conservation Agriculture (CA) and Terracing on Surface Runoff in Qamashi (HEC-HMS 4.14)',
             fontsize=13, fontweight='bold', y=0.98)
fig.text(0.5, 0.01,
         'Note: Relative scenario comparison (Δ%) for an ungauged lumped watershed (51.8 km²); SCS Type II storm, AMC II, no baseflow or channel routing.',
         ha='center', fontsize=8.5, color='#555555', style='italic')

plt.tight_layout(rect=[0, 0.04, 1, 0.93])
plt.savefig('qamashi_hec_hms_comparison.png', dpi=300)
print('Chart saved: qamashi_hec_hms_comparison.png')