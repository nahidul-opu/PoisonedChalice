import plotly.io as pio
import matplotlib.pyplot as plt

mpl_params = {
    "font.family": "DeJavu Serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.0,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.title_fontsize": 10,
    "figure.dpi": 300,
}


pio.templates["custom_matplotlib_like"] = pio.templates["plotly"].update(
    {
        "layout": {
            "font": {
                "family": "Times New Roman, Times, DejaVu Serif",
                "size": 14,
            },
            "title": {
                "font": {
                    "size": 14,
                }
            },
            "xaxis": {
                "title": {
                    "font": {
                        "size": 14,
                    }
                },
                "tickfont": {
                    "size": 14,
                },
            },
            "yaxis": {
                "title": {
                    "font": {
                        "size": 14,
                    }
                },
                "tickfont": {
                    "size": 14,
                },
            },
            "legend": {
                "font": {
                    "size": 14,
                },
                "title": {
                    "font": {
                        "size": 14,
                    }
                },
            },
        }
    }
)
