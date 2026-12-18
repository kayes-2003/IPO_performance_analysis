"""
Step 4 - What drives IPO performance? Market timing + cross-sectional drivers
Needs (same folder): ipo_day1_performance.csv, ipo_post_listing.csv, dse_market_index.csv
Creates: ipo_drivers_table.csv, ipo_timing_tables.csv, ipo_drivers_charts.png
"""
import os, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(HERE, f)
pd.set_option('display.width', 200)
idx = pd.read_csv(P('dse_market_index.csv'), parse_dates=['Date'], index_col='Date').market_index
a = pd.read_csv(P('ipo_day1_performance.csv'), parse_dates=['listing_date'])
b = pd.read_csv(P('ipo_post_listing.csv'))
d = a[a.in_main_sample].merge(b.drop(columns=['listing_year', 'regime']), on='Trading_Code')

# ---- market-condition variables at the listing date
d['mkt_6m'] = [idx.asof(t - pd.Timedelta(days=1)) / idx.asof(t - pd.Timedelta(days=182)) - 1 for t in d.listing_date]
d['ipo_wave'] = [((d.listing_date < t) & (d.listing_date >= t - pd.Timedelta(days=182))).sum() for t in d.listing_date]
d['log_turnover'] = np.log(d.day1_value_mn.clip(lower=1e-3)); d['log_price'] = np.log(d.offer_proxy)
wz = lambda s: s.clip(s.quantile(.05), s.quantile(.95))      # winsorise 5/95

# ================= A. MARKET TIMING (all 2009+ IPOs) =================
q = d.groupby(d.listing_date.dt.to_period('Q')).size().rename('ipos').to_frame()
q = q.reindex(pd.period_range('2009Q1', '2024Q4', freq='Q'), fill_value=0)
q['mkt_6m_start'] = [idx.asof(p.start_time - pd.Timedelta(days=1)) / idx.asof(p.start_time - pd.Timedelta(days=183)) - 1 for p in q.index]
print('Spearman corr: IPOs per quarter vs trailing-6m market return = %.2f (n=%d quarters)' %
      (q.ipos.corr(q.mkt_6m_start, method='spearman'), len(q)))
op = d[(~d.day1_locked) & (~d.possible_corp_action)].copy()
op['market'] = np.where(op.mkt_6m > op.mkt_6m.median(), 'Hot market (6m return above median)', 'Cold market')
op['wave'] = np.where(op.ipo_wave > op.ipo_wave.median(), 'Busy IPO window', 'Quiet IPO window')
rows = []
for col in ['market', 'wave']:
    for k, g in op.groupby(col):
        rows.append(dict(group=k, n=len(g), median_day1_ret=g.ret_day1.median(), median_excess_90d=g.excess_90d.median(),
                         median_excess_180d=g.excess_180d.median(), median_excess_90d_after5=g.excess_90d_after5.median(),
                         median_excess_180d_after5=g.excess_180d_after5.median(), pct_beat_mkt_180d_after5=(g.excess_180d_after5 > 0).mean()))
T = pd.DataFrame(rows).round(3); print('\nOpen-regime IPOs by market condition at listing:\n', T.to_string(index=False))

# ================= B. DRIVERS: terciles =================
tri = lambda s: pd.qcut(s, 3, labels=['Low', 'Mid', 'High'])
tabs = []
for var, name in [('ret_day1', 'Day-1 return'), ('log_turnover', 'Day-1 turnover (value)'), ('offer_proxy', 'Offer-price proxy')]:
    t = op.groupby(tri(op[var]), observed=True).agg(n=('ret_day1', 'size'), median_excess_90d_after5=('excess_90d_after5', 'median'),
                                                    median_excess_180d_after5=('excess_180d_after5', 'median')).round(3)
    t.insert(0, 'driver', name); tabs.append(t.reset_index(names='tercile'))
TT = pd.concat(tabs); print('\nTercile analysis (open regime, clean):\n', TT.to_string(index=False))

# ================= C. OLS with HC3 robust errors =================
def ols(df, y, xs):
    X = df[xs].apply(lambda s: (s - s.mean()) / s.std()); X.insert(0, 'const', 1.0)
    Y = wz(df[y]).values; Xv = X.values; n, k = Xv.shape
    XtXi = np.linalg.inv(Xv.T @ Xv); beta = XtXi @ Xv.T @ Y; e = Y - Xv @ beta
    h = np.einsum('ij,jk,ik->i', Xv, XtXi, Xv); meat = Xv.T @ (Xv * ((e / (1 - h)) ** 2)[:, None])
    se = np.sqrt(np.diag(XtXi @ meat @ XtXi)); t = beta / se
    p = [math.erfc(abs(v) / math.sqrt(2)) for v in t]
    r2 = 1 - e.var() / Y.var()
    return pd.DataFrame(dict(coef=beta, robust_se=se, t=t, p=p), index=X.columns).round(3), r2, n
xs = ['ret_day1', 'log_turnover', 'log_price', 'mkt_6m', 'ipo_wave']
res = {}
for y in ['excess_90d_after5', 'excess_180d_after5']:  # measured from day-5 close: no overlap with day-1 return
    m_, r2, n = ols(op.dropna(subset=[y] + xs), y, xs); res[y] = (m_, r2, n)
    print(f'\nOLS (standardised predictors) -> {y}: n={n}, R2={r2:.2f}\n', m_.to_string())
out = pd.concat({k: v[0] for k, v in res.items()}); out.to_csv(P('ipo_drivers_table.csv'))
pd.concat([T.assign(table='market_condition'), TT.assign(table='terciles')]).to_csv(P('ipo_timing_tables.csv'), index=False)

# locked regime (descriptive)
lk = d[d.day1_locked & ~d.possible_corp_action]
print('\nLocked regime (n=%d): corr of 90d (post-day-5) excess with 6m market return = %.2f ; with offer price = %.2f' %
      (len(lk), lk.excess_90d_after5.corr(lk.mkt_6m, method='spearman'), lk.excess_90d_after5.corr(lk.offer_proxy, method='spearman')))

# ================= charts =================
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].bar(range(len(q)), q.ipos, color='#2a6f97'); ax[0].set_ylabel('IPOs per quarter')
ax[0].set_xticks(range(0, len(q), 4)); ax[0].set_xticklabels([str(p) for p in q.index[::4]], rotation=60, fontsize=8)
a2 = ax[0].twinx(); a2.plot(range(len(q)), q.mkt_6m_start * 100, color='crimson', lw=1.6); a2.set_ylabel('Trailing 6m market return, %', color='crimson')
ax[0].set_title('IPO activity vs market trend')
t1 = TT[TT.driver == 'Day-1 return']; t2 = TT[TT.driver == 'Day-1 turnover (value)']
x = np.arange(3)
ax[1].bar(x - .2, t1.median_excess_180d_after5 * 100, .4, label='by day-1 return tercile', color='#2a6f97')
ax[1].bar(x + .2, t2.median_excess_180d_after5 * 100, .4, label='by day-1 turnover tercile', color='#6a994e')
ax[1].set_xticks(x); ax[1].set_xticklabels(['Low', 'Mid', 'High']); ax[1].axhline(0, color='grey', lw=.8)
ax[1].set_title('Median excess return day 5 -> 180, open-regime IPOs'); ax[1].set_ylabel('%'); ax[1].legend(fontsize=8)
m_ = res['excess_180d_after5'][0].drop('const'); cols = ['#c1121f' if p < .1 else '#8d99ae' for p in m_.p]
ax[2].barh(m_.index, m_.coef * 100, xerr=1.645 * m_.robust_se * 100, color=cols)
ax[2].axvline(0, color='grey', lw=.8); ax[2].set_title('Drivers of excess return, day 5 -> 180 (per 1 s.d.; red = p<0.10)'); ax[2].set_xlabel('percentage points')
plt.tight_layout(); plt.savefig(P('ipo_drivers_charts.png'), dpi=150)