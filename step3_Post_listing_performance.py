"""
Step 3 - Post-listing performance (30/90/180/250 trading days), market-adjusted, risk
Needs (same folder): dse_clean.csv.gz, ipo_sample.csv, ipo_day1_performance.csv
Creates: ipo_post_listing.csv, ipo_post_listing_summary.csv, ipo_post_listing_charts.png, dse_market_index.csv
"""
import os, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(HERE, f)
START_YEAR = 2009
HORIZONS = [30, 90, 180, 250]
CA_THRESHOLD = -0.12      # one-day drop beyond this = probable bonus/split/rights -> flagged

df = pd.read_csv(P('dse_clean.csv.gz'), parse_dates=['Date']).sort_values(['Trading_Code', 'Date'])
df = df[df.Close > 0]

# ---------------- market benchmark: equal-weighted index of ordinary equities ----------------
def is_equity(c):
    if c in ('DSEX', 'DS30', 'DSES'): return False
    if re.search(r'BOND$|^DEB|SUKUK|1PB$|MF\d*$|MF1|IMF$|1STMF|GLDNJMF|TRUSTB1MF|PRIME1ICBA|RELIANCE1|GRAMEENS2|'
                 r'ICBAMCL|SEMLLECMF|SEMLIBBLSF|SEMLFBSLGF|VAMLRBBF|VAMLBDMF1|FBFIF|CAPITECGBF|ATCSLGF|ICB1STNRB|'
                 r'ICB2NDNRB|ICB3RDNRB|ICBSONALI1|ICBAGRANI1|ICBEPMF1S1|AIBL1STIMF|EBLNRBMF|PHPMF1|IFILISLMF1', c): return False
    return True
df['r'] = df.groupby('Trading_Code').Close.pct_change()
df['gap'] = df.groupby('Trading_Code').Date.diff().dt.days
mk = df[df.Trading_Code.map(is_equity) & (df.gap <= 7) & (df.r.abs() <= 0.2)]
daily = mk.groupby('Date').r.agg(['mean', 'count'])
daily = daily[daily['count'] >= 30]
idx = (1 + daily['mean']).cumprod().rename('market_index')
idx.to_csv(P('dse_market_index.csv'))
# sanity check vs DSEX where it exists
dsex = df[df.Trading_Code == 'DSEX'].set_index('Date').Close
cmp_ = pd.concat([idx, dsex], axis=1, join='inner').resample('ME').last().pct_change().dropna()
print('monthly return correlation, own index vs DSEX (2014-2022): %.2f' % cmp_.corr().iloc[0, 1])
idx_at = lambda dt: idx.asof(dt)

# ---------------- per-IPO metrics ----------------
ipo = pd.read_csv(P('ipo_day1_performance.csv'), parse_dates=['listing_date'])
ipo = ipo[ipo.listing_year >= START_YEAR]
rows = []
for _, r in ipo.iterrows():
    h = df[(df.Trading_Code == r.Trading_Code) & (df.Date >= r.listing_date)].reset_index(drop=True)
    open0, base_idx = r.offer_proxy, idx_at(r.listing_date - pd.Timedelta(days=1))
    rec = dict(Trading_Code=r.Trading_Code, listing_year=r.listing_year, regime=r.regime, n_rows=len(h))
    c5, d5 = h.loc[4, 'Close'], h.loc[4, 'Date']
    for N in HORIZONS:
        if len(h) >= N:
            cN, dN = h.loc[N - 1, 'Close'], h.loc[N - 1, 'Date']
            rec[f'ret_{N}d'] = cN / open0 - 1
            rec[f'mkt_{N}d'] = idx_at(dN) / base_idx - 1
            rec[f'excess_{N}d'] = rec[f'ret_{N}d'] - rec[f'mkt_{N}d']
            rec[f'ret_{N}d_after5'] = cN / c5 - 1                       # buy at day-5 close
            rec[f'excess_{N}d_after5'] = rec[f'ret_{N}d_after5'] - (idx_at(dN) / idx_at(d5) - 1)
    w = h.iloc[4:180]                                                    # day 5 -> day 180
    if len(w) > 10:
        rec['max_drawdown_5_180'] = (w.Close / w.Close.cummax() - 1).min()
        rec['volatility_ann'] = w.Close.pct_change().std() * np.sqrt(240)
    rec['possible_corp_action'] = bool((h.iloc[10:min(len(h), 250)].Close.pct_change() < CA_THRESHOLD).any())
    path = (h.Close.iloc[:181] / open0).values
    rec['path'] = path if len(path) == 181 else None
    rows.append(rec)
d = pd.DataFrame(rows)
d.drop(columns='path').to_csv(P('ipo_post_listing.csv'), index=False)

# ---------------- summaries ----------------
def summ(g, N):
    x, e = g[f'ret_{N}d'].dropna(), g[f'excess_{N}d'].dropna()
    return pd.Series(dict(n=len(x), median_ret=x.median(), mean_ret=x.mean(), pct_positive=(x > 0).mean(),
                          median_excess=e.median(), mean_excess=e.mean(), pct_beat_market=(e > 0).mean()))
out = []
for label, g in [('All IPOs', d), ('Excl. corp-action flagged', d[~d.possible_corp_action])]:
    for reg, gg in [('All regimes', g)] + list(g.groupby('regime')):
        for N in HORIZONS:
            s = summ(gg, N); s['sample'], s['regime'], s['horizon'] = label, reg, f'{N}d'; out.append(s)
S = pd.DataFrame(out)[['sample', 'regime', 'horizon', 'n', 'median_ret', 'mean_ret', 'pct_positive',
                       'median_excess', 'mean_excess', 'pct_beat_market']]
S.round(3).to_csv(P('ipo_post_listing_summary.csv'), index=False)
pd.set_option('display.width', 220)
print('IPOs:', len(d), '| flagged corp action:', int(d.possible_corp_action.sum()))
print(S[S['sample'] == 'Excl. corp-action flagged'].round(3).to_string(index=False))
print('\nRisk (day5-180), clean sample:')
print(d[~d.possible_corp_action].groupby('regime')[['max_drawdown_5_180', 'volatility_ann']].median().round(3))
print('\nBy year, 90d median excess (clean):')
print(d[~d.possible_corp_action].groupby('listing_year').excess_90d.agg(['count', 'median']).round(3).T.to_string())

# ---------------- charts ----------------
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
cl = d[~d.possible_corp_action]
for reg, col in [('Open day-1 (free trading)', '#2a6f97'), ('Locked day-1 (fixed price)', '#6a994e')]:
    paths = np.vstack([p for p in cl[cl.regime == reg].path if p is not None])
    ax[0].plot(np.arange(1, 182), np.median(paths, axis=0) * 100 - 100, color=col, lw=2, label=f'{reg} (n={len(paths)})')
ax[0].axhline(0, color='grey', lw=.8); ax[0].set_title('Median path vs offer proxy (clean sample)')
ax[0].set_xlabel('Trading days since listing'); ax[0].set_ylabel('%'); ax[0].legend(fontsize=8)
w = S[(S['sample'] == 'Excl. corp-action flagged') & (S.regime != 'All regimes')]
for i, (reg, col) in enumerate([('Open day-1 (free trading)', '#2a6f97'), ('Locked day-1 (fixed price)', '#6a994e')]):
    z = w[w.regime == reg].set_index('horizon').reindex([f'{n}d' for n in HORIZONS])
    ax[1].bar(np.arange(4) + i * 0.38, z.median_excess * 100, 0.38, color=col, label=reg)
ax[1].set_xticks(np.arange(4) + .19); ax[1].set_xticklabels([f'{n}d' for n in HORIZONS])
ax[1].axhline(0, color='grey', lw=.8); ax[1].set_title('Median excess return vs market'); ax[1].set_ylabel('%'); ax[1].legend(fontsize=8)
y = cl.groupby('listing_year').excess_90d.median() * 100
ax[2].bar(y.index, y.values, color=['#2a6f97' if v >= 0 else '#c1121f' for v in y.values])
ax[2].set_title('Median 90-day excess return by listing year'); ax[2].set_ylabel('%'); ax[2].tick_params(axis='x', rotation=60)
plt.tight_layout(); plt.savefig(P('ipo_post_listing_charts.png'), dpi=150)