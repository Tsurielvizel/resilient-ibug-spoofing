import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'sans-serif',
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'figure.dpi': 300
})

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

# Colors matching the rest of the paper
c_naive = '#d95f02'     # orange-red
c_cautious = '#377eb8'  # blue
c_inertial = '#4daf4a'  # green
c_bound = '#222222'     # dark dashed

# Panel A: Success Rate vs Duty Cycle
duty = np.array([0, 10, 25, 50, 75])
succ_naive = np.array([100.0, 60.4, 54.5, 38.05, 19.55])
succ_cautious = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
succ_inertial = np.array([100.0, 99.95, 99.60, 97.95, 93.35])

ax = axes[0]
ax.plot(duty, succ_cautious, '-o', color=c_cautious, linewidth=2.2, markersize=6, label='Cautious (Proposed)')
ax.plot(duty, succ_inertial, '-s', color=c_inertial, linewidth=2.2, markersize=6, label='Inertial (Proposed)')
ax.plot(duty, succ_naive, '-^', color=c_naive, linewidth=2.2, markersize=6, label='Naive (Baseline)')
ax.set_title('(a) Success Rate vs. Attack Duty Cycle')
ax.set_xlabel('Adversary Duty Cycle $T_{\\mathrm{on}} / T_{\\mathrm{cycle}}$ (%)')
ax.set_ylabel('Success Rate (%)')
ax.set_ylim(10, 105)
ax.set_xticks(duty)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower left')

# Panel B: Mean Steps vs Duty Cycle + Theorem 1 Bound
steps_cautious = np.array([133.0, 160.5, 193.8, 296.7, 680.0])
steps_inertial = np.array([133.0, 138.6, 153.8, 216.9, 355.0])
# Theorem 1 bound evaluated at mean N_ideal = 133.0: N_ideal + ceil(N_ideal / (T_off - 3)) * (T_on + 3)
t_on_arr = np.array([0, 4, 10, 20, 30])
t_off_arr = 40 - t_on_arr
n_ideal = 133.0
thm_bound = np.array([
    n_ideal if t_on == 0 else n_ideal + np.ceil(n_ideal / (t_off - 3)) * (t_on + 3)
    for t_on, t_off in zip(t_on_arr, t_off_arr)
])

ax = axes[1]
ax.plot(duty, thm_bound, '--k', linewidth=1.8, marker='d', markersize=5, label='Theorem 1 Upper Bound')
ax.plot(duty, steps_cautious, '-o', color=c_cautious, linewidth=2.2, markersize=6, label='Cautious (Observed Mean)')
ax.plot(duty, steps_inertial, '-s', color=c_inertial, linewidth=2.2, markersize=6, label='Inertial (Observed Mean)')
ax.set_title('(b) Completion Steps vs. Duty Cycle')
ax.set_xlabel('Adversary Duty Cycle $T_{\\mathrm{on}} / T_{\\mathrm{cycle}}$ (%)')
ax.set_ylabel('Mean Steps (Successful Runs)')
ax.set_xticks(duty)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper left')

# Panel C: Success Rate vs Adversary Power alpha_e
alpha_e = np.array([0.5, 1.0, 2.5, 5.0])
p_naive = np.array([68.3, 54.5, 39.2, 30.8])
p_cautious = np.array([100.0, 100.0, 100.0, 100.0])
p_inertial = np.array([99.6, 99.6, 99.6, 99.6])

ax = axes[2]
ax.plot(alpha_e, p_cautious, '-o', color=c_cautious, linewidth=2.2, markersize=6, label='Cautious (Power-Invariant)')
ax.plot(alpha_e, p_inertial, '-s', color=c_inertial, linewidth=2.2, markersize=6, label='Inertial (Power-Invariant)')
ax.plot(alpha_e, p_naive, '-^', color=c_naive, linewidth=2.2, markersize=6, label='Naive (Baseline)')
ax.set_title('(c) Robustness to Spoofing Power $\\alpha_e$')
ax.set_xlabel('Adversary Signal Strength $\\alpha_e$ (at 25% Duty)')
ax.set_ylabel('Success Rate (%)')
ax.set_ylim(20, 105)
ax.set_xticks(alpha_e)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='center right')

plt.tight_layout()
plt.savefig('sensitivity_analysis.png', dpi=300, bbox_inches='tight')
print("Saved sensitivity_analysis.png successfully.")

