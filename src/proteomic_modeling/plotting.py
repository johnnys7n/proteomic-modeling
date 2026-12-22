from math import ceil

import matplotlib.pyplot as plt


def plot_distributions(proteins, columns=4):
    fig, axes = plt.subplots(
        ceil(len(proteins.columns) / columns),
        columns,
        squeeze=False,
        layout="constrained",
        figsize=(columns * 3, ceil(len(proteins.columns) / columns) * 2.5),
    )
    for ax, (name, x) in zip(axes.flat, proteins.items()):
        ax.hist(x.dropna())
        ax.set_title(name)
    for ax in list(axes.flat)[len(proteins.columns) :]:
        ax.remove()
    return fig
