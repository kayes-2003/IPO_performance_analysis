"""
Step 2 - IPO listing-day / early performance
Needs (same folder): dse_clean.csv.gz, ipo_sample.csv   (both created by step 1)
Creates: ipo_day1_performance.csv, ipo_day1_summary_by_year.csv, ipo_day1_charts.png
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(HERE, f)
START_YEAR = 2009          # 2008 cohort kept in the file but flagged (set to 2008 to include)

df  = pd.read_csv(P('dse_clean.csv.gz'), parse_dates=['Date']).sort_values(['Trading_Code', 'Date'])
ipo = pd.read_csv(P('ipo_sample.csv'), parse_dates=['listing_date', 'last_row'])
ipo = ipo[ipo.include].copy()

rows = []
for _, r in ipo.iterrows():
    h = df[(df.Trading_Code == r.Trading_Code) & (df.Date >= r.listing_date)].head(10).reset_index(drop=True)
    if len(h) < 5: continue
    o, hi, lo, c, v = h.loc[0, ['Open', 'High', 'Low', 'Close', 'Volume']]
    rows.append(dict(
        Trading_Code=r.Trading_Code, listing_date=r.listing_date, listing_year=r.listing_year,
        offer_proxy=o, day1_high=hi, day1_low=lo, day1_close=c, day1_volume=v,
        day1_value_mn=c * v / 1e6,
        day1_locked=bool(o == hi == lo == c),                 # flat day-1 = fixed-price listing day
        ret_day1=c / o - 1, range_day1=hi / lo - 1, max_gain_day1=hi / o - 1,
        ret_day2=h.loc[1, 'Close'] / c - 1,
        ret_to_day3=h.loc[2, 'Close'] / o - 1,
        ret_to_day5=h.loc[4, 'Close'] / o - 1,
        ret_to_day10=(h.loc[9, 'Close'] / o - 1) if len(h) >= 10 else np.nan,
        vol_day2=h.loc[1, 'Volume']))
d = pd.DataFrame(rows)
d['regime'] = np.where(d.day1_locked, 'Locked day-1 (fixed price)', 'Open day-1 (free trading)')
d['in_main_sample'] = d.listing_year >= START_YEAR
d.to_csv(P('ipo_day1_performance.csv'), index=False)

m = d[d.in_main_sample]
def summ(g):
    return pd.Series(dict(
        n=len(g), locked_share=g.day1_locked.mean(),
        median_ret_day1=g.ret_day1.median(), mean_ret_day1=g.ret_day1.mean(),
        median_ret_day5=g.ret_to_day5.median(), mean_ret_day5=g.ret_to_day5.mean(),
        pct_positive_day5=(g.ret_to_day5 > 0).mean(), median_day1_value_mn=g.day1_value_mn.median()))
by_year = m.groupby('listing_year').apply(summ, include_groups=False)
by_year.round(3).to_csv(P('ipo_day1_summary_by_year.csv'))
pd.set_option('display.width', 200)
print('MAIN SAMPLE n =', len(m), '| locked day-1:', int(m.day1_locked.sum()))
print(by_year.round(3).to_string())
print(m.groupby('regime').apply(summ, include_groups=False).round(3).T.to_string())
print('overall', summ(m).round(3).to_dict())

# charts
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
op = m[~m.day1_locked]
ax[0].hist(op.ret_day1 * 100, bins=25, color='#2a6f97', edgecolor='white')
ax[0].axvline(op.ret_day1.median() * 100, color='crimson', ls='--', label=f'median {op.ret_day1.median()*100:.1f}%')
ax[0].set_title(f'Day-1 return, open-trading IPOs (n={len(op)})'); ax[0].set_xlabel('% (close vs open)'); ax[0].legend()
ax[1].bar(by_year.index, by_year.median_ret_day5 * 100, color=['#2a6f97' if x >= 0 else '#c1121f' for x in by_year.median_ret_day5])
ax[1].set_title('Median return to day 5 (vs day-1 open), by year'); ax[1].set_ylabel('%'); ax[1].tick_params(axis='x', rotation=60)
ax[2].bar(by_year.index, by_year.locked_share * 100, color='#6a994e')
ax[2].set_title('Share of IPOs with locked fixed-price day 1'); ax[2].set_ylabel('%'); ax[2].tick_params(axis='x', rotation=60)
plt.tight_layout(); plt.savefig(P('ipo_day1_charts.png'), dpi=150)