import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter, FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

#Fixed colour per model: the same model keeps the same colour in every figure
MODEL_COLORS = {
    'WassersteinCVaR': '#2a78d6',     #blue
    'WassersteinCVaR_BL': '#eb6834',  #orange
    'EqualWeight': '#1baf7a',         #aqua
    'MinVariance': '#eda100',         #yellow
    'MarketCap': '#e87ba4',           #magenta
}
FREQ_COLORS = {'Weekly': '#6da7ec', 'Monthly': '#184f95'} #Light/dark blue: ordered by rebalancing frequency
TEXT, TEXT_2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
TEST_LINE = '#8a8985'

#How to read each metric of the summary table: (format, short note on what is better, English label)
#Keys are the Spanish names written by summary_stats in backtest.py
METRICS = {
    'CAGR': ('pct', 'higher = better', 'CAGR'),
    'Vol anual': ('pct', 'lower = better', 'Annual volatility'),
    'Sharpe': ('num', 'higher = better', 'Sharpe ratio'),
    'CVaR': ('pct', 'lower = better', None), #Matched by prefix: the label includes beta (e.g. 'CVaR 95% diario')
    'Max drawdown': ('pct', 'closer to 0 = better', 'Max drawdown'),
    'Turnover medio': ('pct', 'lower = better', 'Average turnover'),
    'Costes totales': ('pct', 'lower = better', 'Total costs'),
}


def set_style():
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
        'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_2, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'xtick.color': TEXT_2, 'ytick.color': TEXT_2, 'text.color': TEXT,
        'lines.linewidth': 1.6, 'legend.frameon': False, 'legend.fontsize': 8,
    })


def _color(name: str) -> str:
    return MODEL_COLORS.get(name, TEXT_2)


def _metric_info(metric: str) -> tuple:
    #Returns (format, note, English label) for a metric name of the summary table
    for key, (kind, note, label) in METRICS.items():
        if metric.startswith(key):
            if label is None: #'CVaR 95% diario' -> 'Daily CVaR 95%'
                label = 'Daily ' + metric.replace(' diario', '')
            return kind, note, label
    return 'num', '', metric


def _fmt(value: float, kind: str) -> str:
    if kind == 'pct':
        return f'{value:.2%}' if abs(value) < 0.01 else f'{value:.1%}' #Small numbers (costs) need more decimals
    return f'{value:.2f}'


def _pct_axis(axis):
    axis.set_major_locator(MaxNLocator(nbins= 4))
    axis.set_major_formatter(PercentFormatter(1.0, decimals= None)) #None: decimals adapt to the range


def _spread(positions: np.ndarray, min_gap: float) -> np.ndarray:
    #Moves label positions apart (keeping their order) so that no two are closer than min_gap
    order = np.argsort(positions)
    pos = np.asarray(positions, dtype= float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - np.asarray(positions, dtype= float)[order]).mean() #Recentre so labels stay near their points
    out = np.empty_like(pos)
    out[order] = pos - max(shift, 0) / 2
    return out


def _date_axis(ax):
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _mark_test_start(ax, test_start, label: bool = True):
    x = pd.Timestamp(test_start)
    ax.axvline(x, color= TEST_LINE, linestyle= '--', linewidth= 1)
    if label:
        ax.annotate('Test start', xy= (x, 1), xycoords= ('data', 'axes fraction'), xytext= (4, -4),
                    textcoords= 'offset points', va= 'top', fontsize= 8, color= TEXT_2)


def save_fig(fig, out_dir: str, name: str):
    os.makedirs(out_dir, exist_ok= True)
    fig.savefig(os.path.join(out_dir, f'{name}.png'))


#Loading: everything comes from the Excel written by main.py, so the backtest does not need to run again
def load_results(path: str) -> dict:
    sheets = pd.read_excel(path, sheet_name= None, index_col= 0)
    return {
        'summary': sheets['Resumen test'],
        'wealth': sheets['Riqueza'],
        'returns_net': sheets['Returns netos'],
    }


#1. Performance: cumulative wealth (log scale) on top, drawdown below, same time axis
def plot_performance(returns_net: pd.DataFrame, test_start: str, only_test: bool = False, title: str = ''):
    r = returns_net.loc[test_start:] if only_test else returns_net
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    fig, (ax_w, ax_dd) = plt.subplots(2, 1, figsize= (11, 7), sharex= True, gridspec_kw= {'height_ratios': [2.2, 1]})
    for name in wealth.columns:
        ax_w.plot(wealth.index, wealth[name], color= _color(name), label= name)
        ax_dd.plot(drawdown.index, drawdown[name], color= _color(name), linewidth= 1.2)

    ax_w.set_yscale('log') #Equal vertical distance = equal % change, fair for comparing growth
    ax_w.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
    ax_w.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
    ax_w.axhline(1, color= TEXT_2, linewidth= 0.8)
    ax_w.set_ylabel('Wealth (€1 invested, log scale)')
    period = f'test (from {test_start})' if only_test else 'full backtest'
    ax_w.set_title(f'{title}Cumulative wealth net of costs: {period}')

    #Direct label with the final value at the end of each line, spread so close values do not overlap
    final = wealth.iloc[-1]
    log_final = np.log10(final.to_numpy())
    low, high = np.log10(ax_w.get_ylim())
    label_y = 10 ** _spread(log_final, 0.035 * (high - low))
    for name, yl in zip(wealth.columns, label_y):
        ax_w.annotate(f'{final[name]:.2f}', xy= (wealth.index[-1], yl), xytext= (4, 0), textcoords= 'offset points',
                      va= 'center', fontsize= 8, color= TEXT_2, annotation_clip= False)

    ax_dd.yaxis.set_major_formatter(PercentFormatter(1.0, decimals= 0))
    ax_dd.set_ylabel('Drawdown')
    ax_dd.set_title('Drop from previous peak')
    _date_axis(ax_dd)
    if not only_test:
        _mark_test_start(ax_w, test_start)
        _mark_test_start(ax_dd, test_start, label= False)
    handles, labels = ax_w.get_legend_handles_labels()
    fig.legend(handles, labels, loc= 'lower center', ncol= len(labels), bbox_to_anchor= (0.5, 0))
    fig.tight_layout(rect= (0, 0.04, 1, 1))
    return fig


#2. Summary metrics: one small panel per metric because each one has its own scale
def plot_metrics(summary: pd.DataFrame, title: str = ''):
    metrics = list(summary.index)
    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize= (14, 3 * n_rows), sharey= True)
    axes = axes.ravel()
    models = list(summary.columns)
    y = np.arange(len(models))
    for ax, metric in zip(axes, metrics):
        kind, note, metric_label = _metric_info(metric)
        values = summary.loc[metric]
        ax.barh(y, values, color= [_color(m) for m in models], height= 0.65, edgecolor= 'white', linewidth= 1)
        ax.axvline(0, color= TEXT_2, linewidth= 0.8)
        for yi, v in zip(y, values):
            ax.annotate(_fmt(v, kind), xy= (v, yi), xytext= (3 if v >= 0 else -3, 0), textcoords= 'offset points',
                        ha= 'left' if v >= 0 else 'right', va= 'center', fontsize= 8, color= TEXT_2)
        ax.set_title(f'{metric_label}\n', fontsize= 9)
        ax.text(0, 1.02, note, transform= ax.transAxes, fontsize= 7.5, color= TEXT_2)
        ax.grid(axis= 'y', visible= False)
        if kind == 'pct':
            _pct_axis(ax.xaxis)
        ax.margins(x= 0.25) #Room for the value labels
    ax0 = axes[0]
    ax0.set_yticks(y, models)
    ax0.invert_yaxis()
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle(f'{title}Metrics in the test period', x= 0.01, ha= 'left', fontweight= 'bold')
    fig.tight_layout()
    return fig


#3. Risk vs return: one point per model, with two risk measures side by side
def plot_risk_return(summary: pd.DataFrame, title: str = ''):
    cvar_row = next(idx for idx in summary.index if idx.startswith('CVaR'))
    fig, axes = plt.subplots(1, 2, figsize= (12, 4.8), sharey= True)
    for ax, risk in zip(axes, ['Vol anual', cvar_row]):
        xs, ys = summary.loc[risk], summary.loc['CAGR']
        for name in summary.columns:
            ax.scatter(xs[name], ys[name], s= 70, color= _color(name), edgecolor= 'white', linewidth= 1.5, zorder= 3)
        ax.margins(x= 0.25, y= 0.15)
        ax.autoscale_view()
        #Labels in screen points, spread vertically so that models with almost equal results stay readable
        to_pt = 72 / fig.dpi
        y_pt = np.array([ax.transData.transform((xs[n], ys[n]))[1] * to_pt for n in summary.columns])
        label_pt = _spread(y_pt, 24)
        for name, y0, y1 in zip(summary.columns, y_pt, label_pt):
            moved = abs(y1 - y0) > 3
            ax.annotate(f"{name}\nSharpe {summary.loc['Sharpe', name]:.2f}", xy= (xs[name], ys[name]),
                        xytext= (14 if moved else 7, y1 - y0), textcoords= 'offset points', va= 'center',
                        fontsize= 8, color= TEXT_2,
                        arrowprops= dict(arrowstyle= '-', color= TEST_LINE, linewidth= 0.6) if moved else None)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals= 1))
        risk_label = _metric_info(risk)[2]
        ax.set_xlabel(f'{risk_label} (lower = less risk)')
        ax.set_title(f'CAGR vs {risk_label}')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals= 1))
    axes[0].set_ylabel('CAGR')
    fig.suptitle(f'{title}Risk-return in the test period (top left = better)', x= 0.01, ha= 'left', fontweight= 'bold')
    fig.tight_layout()
    return fig


def _fmt_delta(delta: float, kind: str) -> str:
    if kind == 'pct':
        pp = delta * 100 #Difference between two percentages, in percentage points
        if abs(pp) < 0.005:
            return '≈ 0'
        return f'{pp:+.2f} pp' if abs(pp) < 0.1 else f'{pp:+.1f} pp'
    return '≈ 0' if abs(delta) < 0.005 else f'{delta:+.2f}'


#4. Weekly vs monthly: dumbbell per metric, one row per model, the line joins both frequencies
def plot_frequency_comparison(summaries: dict, title: str = ''):
    labels = list(summaries)
    base, other = labels[0], labels[-1]
    markers = ['o', 's', '^', 'D']
    first = summaries[base]
    metrics, models = list(first.index), list(first.columns)
    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize= (15, 3.4 * n_rows), sharey= True)
    axes = axes.ravel()
    y = np.arange(len(models))
    for ax, metric in zip(axes, metrics):
        kind, note, metric_label = _metric_info(metric)
        values = pd.DataFrame({label: summaries[label].loc[metric, models] for label in labels})
        ax.hlines(y, values.min(axis= 1), values.max(axis= 1), color= '#c3c2b7', linewidth= 2.5, zorder= 1)
        for k, label in enumerate(labels):
            ax.scatter(values[label], y, s= 55, marker= markers[k % len(markers)], color= FREQ_COLORS.get(label, TEXT_2),
                       edgecolor= 'white', linewidth= 1.2, zorder= 3)
        #Change written to the right of each pair
        for yi, model in zip(y, models):
            ax.annotate(_fmt_delta(values.loc[model, other] - values.loc[model, base], kind),
                        xy= (values.loc[model].max(), yi), xytext= (8, 0), textcoords= 'offset points',
                        va= 'center', fontsize= 7.5, color= TEXT_2)
        ax.set_title(f'{metric_label}\n', fontsize= 9)
        ax.text(0, 1.02, note, transform= ax.transAxes, fontsize= 7.5, color= TEXT_2)
        ax.grid(axis= 'y', visible= False)
        if kind == 'pct':
            _pct_axis(ax.xaxis)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins= 4))
        ax.margins(x= 0.35, y= 0.12)
    axes[0].set_yticks(y, models)
    axes[0].invert_yaxis()
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    handles = [Line2D([], [], linestyle= '', marker= markers[k % len(markers)], markersize= 8,
                      color= FREQ_COLORS.get(label, TEXT_2), label= label) for k, label in enumerate(labels)]
    fig.legend(handles= handles, loc= 'upper right', ncol= len(labels), title= f'Rebalancing  (Δ = {other.lower()} − {base.lower()})')
    fig.suptitle(f'{title}Test metrics by rebalancing frequency', x= 0.01, ha= 'left', fontweight= 'bold')
    fig.tight_layout(rect= (0, 0, 1, 0.94))
    return fig


def make_all_plots(path: str, out_dir: str, test_start: str, label: str = '') -> dict:
    data = load_results(path)
    title = f'[{label}] ' if label else ''
    figures = {
        'rendimiento_completo': plot_performance(data['returns_net'], test_start, only_test= False, title= title),
        'rendimiento_test': plot_performance(data['returns_net'], test_start, only_test= True, title= title),
        'metricas_test': plot_metrics(data['summary'], title= title),
        'riesgo_retorno': plot_risk_return(data['summary'], title= title),
    }
    for name, fig in figures.items():
        save_fig(fig, out_dir, name)
    return data


def make_report(files: dict, test_start: str, out_dir: str = 'graficos'):
    #files: {'Weekly': 'resultados_portfolio_weekly.xlsx', 'Monthly': ...}; missing files are skipped
    set_style()
    summaries = {}
    for label, path in files.items():
        if not os.path.exists(path):
            print(f"No existe {path}: se omiten los gráficos {label}")
            continue
        data = make_all_plots(path, os.path.join(out_dir, label.lower()), test_start, label)
        summaries[label] = data['summary']
    if len(summaries) > 1:
        save_fig(plot_frequency_comparison(summaries), out_dir, 'comparacion_frecuencias')
    print(f"Gráficos guardados en {os.path.abspath(out_dir)}")


if __name__ == '__main__':
    #Regenerate the figures from the saved Excels without running the backtest again
    #Keep TEST_START in line with main.py
    TEST_START = '2024-11-01'
    make_report({'Weekly': 'resultados_portfolio_weekly.xlsx', 'Monthly': 'resultados_portfolio_monthly.xlsx'},
                TEST_START)
    plt.show()