
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ============================================================
# Experimental results (%)
# ============================================================
results = {
    "MVTec AD": {
        "beta": {
            0.00: {"I-AUROC": 95.56, "P-AP": 53.53, "AUPRO": 88.51},
            0.25: {"I-AUROC": 95.55, "P-AP": 60.92, "AUPRO": 91.90},
            0.50: {"I-AUROC": 95.60, "P-AP": 61.50, "AUPRO": 92.33},
            1.00: {"I-AUROC": 95.65, "P-AP": 61.22, "AUPRO": 92.58},
            2.00: {"I-AUROC": 95.82, "P-AP": 60.33, "AUPRO": 92.73},
        },
        "alpha": {
            0.00: {"I-AUROC": 95.84, "P-AP": 61.43, "AUPRO": 92.39},
            0.25: {"I-AUROC": 95.72, "P-AP": 61.47, "AUPRO": 92.36},
            0.50: {"I-AUROC": 95.60, "P-AP": 61.50, "AUPRO": 92.33},
            0.75: {"I-AUROC": 95.42, "P-AP": 61.53, "AUPRO": 92.31},
            1.00: {"I-AUROC": 95.25, "P-AP": 61.55, "AUPRO": 92.28},
        },
        "lambda_g": {
            0.00: {"I-AUROC": 94.96, "P-AP": 61.50, "AUPRO": 92.33},
            0.25: {"I-AUROC": 95.28, "P-AP": 61.50, "AUPRO": 92.33},
            0.50: {"I-AUROC": 95.60, "P-AP": 61.50, "AUPRO": 92.33},
            0.75: {"I-AUROC": 95.61, "P-AP": 61.50, "AUPRO": 92.33},
            1.00: {"I-AUROC": 95.54, "P-AP": 61.50, "AUPRO": 92.33},
        },
    },
    "VisA": {
        "beta": {
            0.00: {"I-AUROC": 89.45, "P-AP": 31.58, "AUPRO": 87.95},
            0.25: {"I-AUROC": 90.60, "P-AP": 34.49, "AUPRO": 91.66},
            0.50: {"I-AUROC": 90.56, "P-AP": 33.91, "AUPRO": 91.93},
            1.00: {"I-AUROC": 90.14, "P-AP": 32.75, "AUPRO": 92.06},
            2.00: {"I-AUROC": 89.34, "P-AP": 31.45, "AUPRO": 92.13},
        },
        "alpha": {
            0.00: {"I-AUROC": 90.36, "P-AP": 33.95, "AUPRO": 91.97},
            0.25: {"I-AUROC": 90.46, "P-AP": 33.93, "AUPRO": 91.96},
            0.50: {"I-AUROC": 90.56, "P-AP": 33.91, "AUPRO": 91.93},
            0.75: {"I-AUROC": 90.62, "P-AP": 33.88, "AUPRO": 91.91},
            1.00: {"I-AUROC": 90.65, "P-AP": 33.85, "AUPRO": 91.88},
        },
        "lambda_g": {
            0.00: {"I-AUROC": 90.57, "P-AP": 33.91, "AUPRO": 91.93},
            0.25: {"I-AUROC": 90.58, "P-AP": 33.91, "AUPRO": 91.93},
            0.50: {"I-AUROC": 90.56, "P-AP": 33.91, "AUPRO": 91.93},
            0.75: {"I-AUROC": 90.36, "P-AP": 33.91, "AUPRO": 91.93},
            1.00: {"I-AUROC": 90.09, "P-AP": 33.91, "AUPRO": 91.93},
        },
    },
}

# ============================================================
# Plot configuration
# ============================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

datasets = ["MVTec AD", "VisA"]
parameters = ["beta", "alpha", "lambda_g"]
default_value = 0.5

parameter_titles = {
    "beta": r"(a) $\beta$",
    "alpha": r"(b) $\alpha$",
    "lambda_g": r"(c) $\lambda_g$",
}

# GlobalDARD affects only image-level scoring.
metrics_by_parameter = {
    "beta": ["I-AUROC", "P-AP", "AUPRO"],
    "alpha": ["I-AUROC", "P-AP", "AUPRO"],
    "lambda_g": ["I-AUROC", "P-AP", "AUPRO"],
}

styles = {
    "I-AUROC": {
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "P-AP": {
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
    },
    "AUPRO": {
        "color": "#009E73",
        "marker": "^",
        "linestyle": "-.",
    },
}


def format_x_tick(value, position):
    """Show one decimal when the second decimal place is zero."""
    if abs(value - round(value, 1)) < 1e-9:
        return f"{value:.1f}"
    return f"{value:.2f}"


def get_delta(dataset, parameter, metric):
    """Return parameter values and changes relative to parameter=0.5."""
    parameter_results = results[dataset][parameter]
    x_values = sorted(parameter_results)
    default_score = parameter_results[default_value][metric]
    delta_values = [
        parameter_results[value][metric] - default_score
        for value in x_values
    ]
    return x_values, delta_values


def calculate_column_limits(parameter):
    """Use the same y-axis range for both datasets in each column."""
    all_deltas = []

    for dataset in datasets:
        for metric in metrics_by_parameter[parameter]:
            _, deltas = get_delta(dataset, parameter, metric)
            all_deltas.extend(deltas)

    minimum = min(all_deltas)
    maximum = max(all_deltas)
    span = maximum - minimum
    padding = max(0.12 * span, 0.08)

    return minimum - padding, maximum + padding


# ============================================================
# Draw figure
# ============================================================
fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(7.2, 4.4),
    constrained_layout=False,
)

column_limits = {
    parameter: calculate_column_limits(parameter)
    for parameter in parameters
}

for row, dataset in enumerate(datasets):
    for column, parameter in enumerate(parameters):
        ax = axes[row, column]

        for metric in metrics_by_parameter[parameter]:
            x_values, delta_values = get_delta(
                dataset,
                parameter,
                metric,
            )

            ax.plot(
                x_values,
                delta_values,
                label=metric,
                color=styles[metric]["color"],
                marker=styles[metric]["marker"],
                linestyle=styles[metric]["linestyle"],
                linewidth=1.4,
                markersize=4.0,
                markerfacecolor="white",
                markeredgewidth=1.0,
                zorder=3,
            )

        # Reference lines
        ax.axhline(
            0,
            color="#666666",
            linewidth=0.8,
            linestyle=":",
            zorder=1,
        )
        ax.axvline(
            default_value,
            color="#999999",
            linewidth=0.8,
            linestyle="--",
            zorder=1,
        )

        ax.set_xticks(sorted(results[dataset][parameter]))
        ax.xaxis.set_major_formatter(FuncFormatter(format_x_tick))
        ax.set_ylim(column_limits[parameter])
        ax.grid(
            axis="y",
            color="#D9D9D9",
            linewidth=0.5,
            linestyle=":",
            alpha=0.8,
        )

        if row == 0:
            ax.set_title(parameter_titles[parameter], pad=5)

        if column == 0:
            ax.set_ylabel(
                f"{dataset}\n"
                r"$\Delta$ Performance (points)"
            )

        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

        ax.tick_params(
            direction="in",
            length=3,
            width=0.7,
        )

# Shared legend
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=3,
    frameon=False,
    handlelength=2.4,
    columnspacing=1.8,
)

fig.subplots_adjust(
    left=0.11,
    right=0.985,
    bottom=0.11,
    top=0.88,
    wspace=0.30,
    hspace=0.38,
)

# ============================================================
# Save
# ============================================================
fig.savefig(
    "parameter_sensitivity.pdf",
    bbox_inches="tight",
)
fig.savefig(
    "parameter_sensitivity.png",
    dpi=600,
    bbox_inches="tight",
)

plt.show()
