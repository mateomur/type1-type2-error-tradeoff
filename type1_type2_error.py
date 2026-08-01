"""
Type I vs Type II Error — Fraud Detection Threshold Trade-off
LinkedIn Statistics Series — Post 10

Scenario: a bank scores every transaction for fraud risk. Moving the
decision threshold trades Type I error (legitimate transactions flagged
as fraud) against Type II error (fraudulent transactions waved through).

Single combined panel, matching the Post 1 format (LLN vs CLT):
one PNG, two subplots side by side.
"""

import logging
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Suppress matplotlib font-manager warnings (Montserrat is local-only)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# ── Palette (Posts 7–10 pastel set) ─────────────────────────────
MINT   = "#84dcc6"
LMINT  = "#a5ffd6"
SALMON = "#ffa69e"
CORAL  = "#ff686b"
DARK   = "#2d4a45"
MUTED  = "#6b8a85"
CREAM  = "#f0fdf9"
BG     = "#ffffff"

plt.rcParams['font.family'] = 'Montserrat'
plt.rcParams['text.color'] = DARK
plt.rcParams['axes.edgecolor'] = MUTED
plt.rcParams['axes.labelcolor'] = DARK
plt.rcParams['xtick.color'] = MUTED
plt.rcParams['ytick.color'] = MUTED

# ── Distributions ────────────────────────────────────────────────
# H0: legitimate transaction risk score ~ N(50, 15)
# H1: fraudulent transaction risk score ~ N(85, 15)
mean0, std0 = 50, 15
mean1, std1 = 85, 15
threshold = 65  # decision threshold chosen by the bank

x = np.linspace(0, 140, 1000)
h0_pdf = norm.pdf(x, mean0, std0)
h1_pdf = norm.pdf(x, mean1, std1)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG)
fig.suptitle(
    "Type I vs Type II Error",
    fontsize=20, fontweight='bold', color=DARK, x=0.02, ha='left', y=1.02
)
fig.text(
    0.02, 0.955,
    "Fraud detection threshold: every decision is a trade-off",
    fontsize=11, color=MUTED, ha='left'
)

# ── Panel 1: overlapping distributions with shaded error zones ──
ax1 = axes[0]
ax1.set_facecolor(BG)

ax1.plot(x, h0_pdf, color=MINT, linewidth=2.5, label='H0: Legitimate transaction')
ax1.plot(x, h1_pdf, color=LMINT, linewidth=2.5, label='H1: Fraudulent transaction')
ax1.fill_between(x, h0_pdf, color=MINT, alpha=0.15)
ax1.fill_between(x, h1_pdf, color=LMINT, alpha=0.15)

# Type I error: H0 mass beyond threshold (false positive)
x_t1 = x[x >= threshold]
ax1.fill_between(x_t1, norm.pdf(x_t1, mean0, std0), color=CORAL, alpha=0.75,
                  label='Type I error (false positive)')

# Type II error: H1 mass before threshold (false negative)
x_t2 = x[x <= threshold]
ax1.fill_between(x_t2, norm.pdf(x_t2, mean1, std1), color=SALMON, alpha=0.75,
                  label='Type II error (false negative)')

ax1.axvline(threshold, color=DARK, linestyle='--', linewidth=1.5)
ax1.annotate(
    f'Threshold = {threshold}', xy=(threshold, ax1.get_ylim()[1]*0.92),
    xytext=(threshold + 8, ax1.get_ylim()[1]*0.92),
    fontsize=10, color=DARK, fontweight='bold'
)

ax1.set_title('Where the Errors Live', fontsize=13, fontweight='bold', color=DARK, pad=12)
ax1.set_xlabel('Fraud risk score')
ax1.set_ylabel('Density')
ax1.legend(loc='upper left', fontsize=8.5, frameon=False)
for spine in ['top', 'right']:
    ax1.spines[spine].set_visible(False)

# ── Panel 2: threshold trade-off curve ──────────────────────────
ax2 = axes[1]
ax2.set_facecolor(BG)

thresholds = np.linspace(20, 115, 300)
type1_rate = 1 - norm.cdf(thresholds, mean0, std0)   # P(flag | legitimate)
type2_rate = norm.cdf(thresholds, mean1, std1)        # P(miss | fraud)

ax2.plot(thresholds, type1_rate, color=CORAL, linewidth=2.5, label='Type I error rate')
ax2.plot(thresholds, type2_rate, color=SALMON, linewidth=2.5, label='Type II error rate')

chosen_t1 = 1 - norm.cdf(threshold, mean0, std0)
chosen_t2 = norm.cdf(threshold, mean1, std1)
ax2.axvline(threshold, color=DARK, linestyle='--', linewidth=1.5)
ax2.scatter([threshold, threshold], [chosen_t1, chosen_t2], color=DARK, zorder=5, s=35)

ax2.annotate(
    'Chosen threshold\nno error-free option',
    xy=(threshold, max(chosen_t1, chosen_t2)),
    xytext=(threshold + 10, max(chosen_t1, chosen_t2) + 0.18),
    fontsize=9, color=DARK, fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=DARK, lw=1.2)
)

ax2.set_title('The Trade-off', fontsize=13, fontweight='bold', color=DARK, pad=12)
ax2.set_xlabel('Decision threshold')
ax2.set_ylabel('Error rate')
ax2.set_ylim(-0.05, 1.05)
ax2.legend(loc='upper center', fontsize=8.5, frameon=False)
for spine in ['top', 'right']:
    ax2.spines[spine].set_visible(False)

# ── Footer annotation (credibility line, matching Post 1 style) ─
fig.text(
    0.02, -0.02,
    "H0 ~ N(50, 15) | H1 ~ N(85, 15) | threshold = 65 | simulation by @mateomur",
    fontsize=8, color=MUTED, ha='left'
)

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
fig.savefig('type1_type2_tradeoff.png', dpi=200, bbox_inches='tight', facecolor=BG)
print("Saved: type1_type2_tradeoff.png")
