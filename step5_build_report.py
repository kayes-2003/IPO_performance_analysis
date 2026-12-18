"""
Step 5 - Build the final PDF report from the outputs of steps 1-4 (same folder).
Needs: reportlab, matplotlib, pandas, numpy
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)

HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(HERE, f)
AUTHOR = 'Syed Kayes Mahmud'          # <- edit
BLUE, GREEN, RED, GREY = '#2a6f97', '#6a994e', '#c1121f', '#8d99ae'
OPEN, LOCK = 'Open day-1 (free trading)', 'Locked day-1 (fixed price)'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.spines.top': False, 'axes.spines.right': False})

# ------------------------------------------------------------------ data
d1 = pd.read_csv(P('ipo_day1_performance.csv'), parse_dates=['listing_date']); m1 = d1[d1.in_main_sample]
pl = pd.read_csv(P('ipo_post_listing.csv')); S = pd.read_csv(P('ipo_post_listing_summary.csv'))
drv = pd.read_csv(P('ipo_drivers_table.csv'), index_col=[0, 1]); tim = pd.read_csv(P('ipo_timing_tables.csv'))
idx = pd.read_csv(P('dse_market_index.csv'), parse_dates=['Date'], index_col='Date').market_index
byyear = pd.read_csv(P('ipo_day1_summary_by_year.csv'))
n_all, n_open, n_lock = len(m1), int((~m1.day1_locked).sum()), int(m1.day1_locked.sum())
op1 = m1[~m1.day1_locked]; lk1 = m1[m1.day1_locked]
n_flag = int(pl.possible_corp_action.sum()); clean = pl[~pl.possible_corp_action]
def srow(reg, h, col):
    r = S[(S['sample'] == 'Excl. corp-action flagged') & (S.regime == reg) & (S.horizon == h)]
    return float(r[col].iloc[0]), int(r['n'].iloc[0])
pct = lambda x, dp=0: f'{x*100:+.{dp}f}%'
pc = lambda x, dp=0: f'{x*100:.{dp}f}%'

# ------------------------------------------------------------------ figures
# Fig 1: day-1 distribution + day-5 median by year
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax[0].hist(op1.ret_day1 * 100, bins=25, color=BLUE, edgecolor='white')
ax[0].axvline(op1.ret_day1.median() * 100, color=RED, ls='--', label=f'median {op1.ret_day1.median()*100:.1f}%')
ax[0].set_title(f'Day-1 return, open-trading IPOs (n={n_open})'); ax[0].set_xlabel('% (close vs open)'); ax[0].legend(frameon=False)
by = m1.groupby('listing_year').ret_to_day5.median() * 100
ax[1].bar(by.index, by.values, color=[BLUE if v >= 0 else RED for v in by.values])
ax[1].set_title('Median return to day 5 vs day-1 open, by year'); ax[1].set_ylabel('%'); ax[1].tick_params(axis='x', rotation=60)
plt.tight_layout(); plt.savefig(P('report_fig1.png'), dpi=200); plt.close()

# Fig 2: median path + excess by horizon
df = pd.read_csv(P('dse_clean.csv.gz'), parse_dates=['Date']).sort_values(['Trading_Code', 'Date'])
g = {t: x for t, x in df.groupby('Trading_Code')}
paths = {OPEN: [], LOCK: []}
cl = clean.merge(m1[['Trading_Code', 'listing_date', 'offer_proxy']], on='Trading_Code')
for _, r in cl.iterrows():
    h = g[r.Trading_Code]; h = h[h.Date >= r.listing_date].Close.values[:181]
    if len(h) == 181: paths[r.regime].append(h / r.offer_proxy)
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
for reg, col in [(OPEN, BLUE), (LOCK, GREEN)]:
    a = np.vstack(paths[reg]); ax[0].plot(np.arange(1, 182), np.median(a, axis=0) * 100 - 100, color=col, lw=1.8, label=f'{reg.split(" (")[0]} (n={len(a)})')
ax[0].axhline(0, color=GREY, lw=.7); ax[0].set_title('Median price path vs offer proxy (clean sample)')
ax[0].set_xlabel('Trading days since listing'); ax[0].set_ylabel('%'); ax[0].legend(frameon=False, fontsize=7)
H = ['30d', '90d', '180d', '250d']
for i, (reg, col) in enumerate([(OPEN, BLUE), (LOCK, GREEN)]):
    v = [srow(reg, h, 'median_excess')[0] * 100 for h in H]
    ax[1].bar(np.arange(4) + i * .38, v, .38, color=col, label=reg.split(' (')[0])
ax[1].set_xticks(np.arange(4) + .19); ax[1].set_xticklabels(H); ax[1].axhline(0, color=GREY, lw=.7)
ax[1].set_ylim(-45, 190); ax[1].set_title('Median excess return vs market'); ax[1].set_ylabel('%'); ax[1].legend(frameon=False, fontsize=7, ncol=2, loc='upper center')
plt.tight_layout(); plt.savefig(P('report_fig2.png'), dpi=200); plt.close()

# Fig 3: IPO activity vs market + driver coefficients
q = m1.groupby(m1.listing_date.dt.to_period('Q')).size().rename('ipos')
q = q.reindex(pd.period_range('2009Q1', '2024Q4', freq='Q'), fill_value=0).to_frame()
q['mkt'] = [idx.asof(p.start_time - pd.Timedelta(days=1)) / idx.asof(p.start_time - pd.Timedelta(days=183)) - 1 for p in q.index]
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax[0].bar(range(len(q)), q.ipos, color=BLUE); ax[0].set_ylabel('IPOs per quarter')
ax[0].set_xticks(range(0, len(q), 8)); ax[0].set_xticklabels([str(p.year) for p in q.index[::8]])
a2 = ax[0].twinx(); a2.plot(range(len(q)), q.mkt * 100, color=RED, lw=1.3); a2.set_ylabel('Trailing 6m market return, %', color=RED)
a2.spines['right'].set_visible(True); ax[0].set_title('IPO activity vs market trend')
dd = drv.loc['excess_180d_after5'].drop('const')
names = {'ret_day1': 'Day-1 return', 'log_turnover': 'Day-1 turnover', 'log_price': 'Offer price', 'mkt_6m': 'Market 6m return', 'ipo_wave': 'IPO wave'}
ax[1].barh([names[i] for i in dd.index], dd.coef * 100, xerr=1.645 * dd.robust_se * 100, color=[RED if p < .1 else GREY for p in dd.p])
ax[1].axvline(0, color='k', lw=.6); ax[1].set_xlabel('percentage points per 1 s.d. (red: p<0.10)')
ax[1].set_title('Drivers of excess return, day 5 to 180')
plt.tight_layout(); plt.savefig(P('report_fig3.png'), dpi=200); plt.close()

# ------------------------------------------------------------------ styles
ss = lambda n, **k: ParagraphStyle(n, fontName=k.pop('font', 'Helvetica'), **k)
T = ss('t', fontSize=22, leading=26, textColor=colors.HexColor('#1b263b'), font='Helvetica-Bold', spaceAfter=4)
ST = ss('st', fontSize=11, leading=14, textColor=colors.HexColor('#415a77'), spaceAfter=10)
H1 = ss('h1', fontSize=13.5, leading=17, textColor=colors.HexColor('#1b263b'), font='Helvetica-Bold', spaceBefore=10, spaceAfter=5)
B = ss('b', fontSize=9.3, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
BL = ss('bl', fontSize=9.3, leading=13, leftIndent=11, bulletIndent=0, spaceAfter=3)
SM = ss('sm', fontSize=7.6, leading=10, textColor=colors.HexColor('#555555'), spaceAfter=3)
CAP = ss('cap', fontSize=8, leading=10, textColor=colors.HexColor('#415a77'), font='Helvetica-Oblique', spaceAfter=6)
cellL = ss('cl', fontSize=8, leading=10); cellH = ss('ch', fontSize=8, leading=10, textColor=colors.white, font='Helvetica-Bold')
bul = lambda t: Paragraph(t, BL, bulletText='\u2022')
def table(data, widths, hl_rows=()):
    rows = [[Paragraph(str(c), cellH if i == 0 else cellL) for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1b263b')), ('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#cccccc')),
          ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f4f6f8')]), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]
    t.setStyle(TableStyle(st)); return t
img = lambda f: Image(P(f), width=17 * cm, height=17 * cm * 2.9 / 7.4)

# ------------------------------------------------------------------ numbers for text
o30, o90, o180, o250 = [srow(OPEN, h, 'median_excess')[0] for h in H]
l90, l180 = srow(LOCK, '90d', 'median_ret')[0], srow(LOCK, '180d', 'median_excess')[0]
o180ret = srow(OPEN, '180d', 'median_ret')[0]; o180beat = srow(OPEN, '180d', 'pct_beat_market')[0]; l180beat = srow(LOCK, '180d', 'pct_beat_market')[0]
n_open_c, n_lock_c = srow(OPEN, '180d', 'median_ret')[1], srow(LOCK, '180d', 'median_ret')[1]
l5 = lk1.ret_to_day5.median()
tm = tim[tim.table == 'market_condition'].set_index('group')
hot, cold = tm.loc['Hot market (6m return above median)'], tm.loc['Cold market']
c180 = drv.loc[('excess_180d_after5', 'ret_day1')]; t180 = drv.loc[('excess_180d_after5', 'log_turnover')]
r2 = {'excess_90d_after5': 0.08, 'excess_180d_after5': 0.11}
terc = tim[(tim.table == 'terciles') & (tim.driver == 'Day-1 turnover (value)')].set_index('tercile')
dd2 = drv.loc['excess_90d_after5']; dprice = dd2.loc['log_price']

# ------------------------------------------------------------------ document
doc = SimpleDocTemplate(P('DSE_IPO_Performance_Report.pdf'), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.7 * cm, title='DSE IPO Performance Analysis', author=AUTHOR)
s = []
s += [Paragraph('DSE IPO Performance Analysis', T),
      Paragraph(f'Listing-day behaviour, aftermarket returns, market timing and drivers of {n_all} IPOs on the Dhaka Stock Exchange, 2009\u20132024', ST),
      Paragraph(f'Prepared by {AUTHOR} \u2022 Source: DSE daily OHLCV data (1999\u20132025), cleaned and analysed in Python', SM), Spacer(1, 4)]
box = [[Paragraph('<b>Key findings</b>', ss('kf', fontSize=10.5, leading=13, textColor=colors.HexColor('#1b263b')))],
       [bul(f'<b>Two regimes.</b> {n_open} IPOs listed with free first-day trading (mostly 2009\u201319); {n_lock} (almost all 2020 onwards) listed at a fixed first-day price, then stepped up through daily price limits.')],
       [bul(f'<b>Open-trading IPOs lost ground.</b> Median day-1 return {pct(op1.ret_day1.median(),1)}, but by day 180 the median IPO was {pct(o180ret)} versus its first-day open and {pct(o180)} versus the market; only {pc(o180beat)} beat the market.')],
       [bul(f'<b>Fixed-price IPOs surged.</b> Median return of {pct(l5)} by day 5 and {pct(l90)} by day 90, driven largely by price-limit mechanics (and, from mid-2022, the market-wide floor-price rule).')],
       [bul(f'<b>Timing did not help.</b> Listing in a hot market or a busy IPO window did not improve aftermarket returns, and the first-day pop did not predict later performance.')],
       [bul(f'<b>One suggestive signal.</b> Heavy first-day turnover was linked with weaker later returns (p={t180.p:.3f}), consistent with over-hyped issues.')]]
bt = Table(box, colWidths=[17 * cm]); bt.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), .8, colors.HexColor('#415a77')), ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eef2f7')),
                                                             ('LEFTPADDING', (0, 0), (-1, -1), 8), ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
s += [bt, Spacer(1, 8)]

s += [Paragraph('1. Data and method', H1),
      Paragraph('<b>Data repair.</b> The raw file contained a hidden defect: for 2006 to mid-2022, any date with a day number of 12 or below had its day and month swapped. '
                'This was identified because trades appeared on Fridays and Saturdays (when DSE is closed) only on those dates. I repaired the dates using weekday validity and '
                'price continuity per ticker, which reduced conflicting same-day records from over 20,000 to 664 and aligned listing dates with known history (e.g. Grameenphone, Nov 2009; Robi, Dec 2020). '
                'About 64,000 exact duplicate rows were also removed.', B),
      Paragraph(f'<b>IPO sample.</b> A listing date is the first day with positive volume. From 214 candidates listed since 2008 I removed ticker renames (22), stocks with fewer than 60 trading days (10) and a batch data artifact (5); '
                f'funds, bonds and indices were excluded. The analysis uses the {n_all} IPOs from 2009 onwards. Because the data contain no offer prices, the day-1 open is used as an offer-price proxy.', B),
      Paragraph(f'<b>Regimes and benchmark.</b> IPOs whose first day is flat (open = high = low = close) are classed as fixed-price listings. Returns are compared with an equal-weighted index of all ordinary DSE equities built from the same data '
                f'(monthly correlation 0.86 with the DSEX, 2014\u201322). Price data are not adjusted for splits or bonus shares, so {n_flag} IPOs with probable corporate actions in their first year are excluded from long-horizon results; '
                'excluding them does not change the conclusions (see Limitations).', B)]
yr = byyear[['listing_year', 'n', 'locked_share', 'median_ret_day1', 'median_ret_day5', 'pct_positive_day5']]
td = [['Listing year', 'IPOs', 'Fixed-price day 1', 'Median day-1 return', 'Median return to day 5', '% positive at day 5']]
for _, r in yr.iterrows():
    td.append([int(r.listing_year), int(r.n), pc(r.locked_share), pct(r.median_ret_day1, 1), pct(r.median_ret_day5, 1), pc(r.pct_positive_day5)])
s += [PageBreak(), Paragraph('2. Listing-day performance', H1),
      Paragraph(f'Among the {n_open} open-trading IPOs the median first-day return was {pct(op1.ret_day1.median(),1)}; {pc((op1.ret_day1>0).mean())} closed above their open and {pc((op1.ret_day1>0.2).mean())} gained more than 20%, '
                f'while {pc((op1.ret_day1<0).mean())} closed lower, so outcomes were widely dispersed (from -51% to +142%). The median return to day 5 was about {op1.ret_to_day5.median()*100:.0f}%: the early pop mostly faded. '
                f'For fixed-price IPOs the first day is flat by construction; the story is the next days, when prices stepped up by 50% (2020) and then by about 10% a day, giving a median {pct(l5)} by day 5.', B),
      Spacer(1, 2), table(td, [2.4 * cm, 1.6 * cm, 3 * cm, 3.2 * cm, 3.6 * cm, 3.2 * cm]),
      Paragraph('Table 1. Listing-day and day-5 performance by listing year (median across IPOs). Returns are measured against the day-1 open.', CAP),
      img('report_fig1.png'), Paragraph('Figure 1. Dispersion of day-1 returns and median early return by year.', CAP)]

s += [PageBreak(), Paragraph('3. Post-listing performance', H1),
      Paragraph(f'Over longer horizons the two regimes diverge sharply. Open-trading IPOs drifted lower: the median stock was {pct(o180ret)} versus its first-day open after 180 trading days, '
                f'trailing the market by a median {abs(o180*100):.0f} percentage points, and only {pc(o180beat)} beat the market. The shortfall widened at 250 days ({pct(o250)} median excess). '
                f'Fixed-price IPOs gained a median {pct(l90)} within 90 days and {pc(l180beat)} beat the market at 180 days, although most of that gain occurred in the first ten days and then plateaued.', B)]
td = [['Regime', 'Horizon', 'IPOs', 'Median return', 'Median excess vs market', '% positive', '% beating market']]
for reg, lab in [(OPEN, 'Open day-1'), (LOCK, 'Fixed-price day-1')]:
    for h in H:
        mr, n = srow(reg, h, 'median_ret'); me = srow(reg, h, 'median_excess')[0]
        td.append([lab, h, n, pct(mr, 1), pct(me, 1), pc(srow(reg, h, 'pct_positive')[0]), pc(srow(reg, h, 'pct_beat_market')[0])])
s += [table(td, [3.2 * cm, 1.8 * cm, 1.4 * cm, 2.6 * cm, 3.6 * cm, 2.1 * cm, 2.6 * cm]),
      Paragraph(f'Table 2. Aftermarket returns from the day-1 open, trading days since listing. Clean sample: IPOs with probable corporate actions excluded (n={n_open_c} open-trading, {n_lock_c} fixed-price at 180 days).', CAP),
      img('report_fig2.png'), Paragraph('Figure 2. Median price path against the offer proxy, and median market-adjusted return by horizon.', CAP),
      Paragraph(f'Risk was substantial in both groups: the median maximum drawdown between day 5 and day 180 was roughly 42\u201344%, with annualised volatility of about 48\u201358%.', B)]

s += [PageBreak(), Paragraph('4. Market timing and drivers', H1),
      Paragraph(f'<b>Timing.</b> IPO counts per quarter had only a weak relationship with the prior six-month market trend (rank correlation 0.19). For open-trading IPOs, listing in a hot market (above-median six-month market return) '
                f'produced no better aftermarket result than listing in a cold one: median 180-day excess return from day 5 was {pct(hot.median_excess_180d_after5)} versus {pct(cold.median_excess_180d_after5)}. '
                f'A busy IPO window versus a quiet one also made no meaningful difference.', B),
      Paragraph(f'<b>Drivers.</b> A robust regression of excess return after day 5 on standardised predictors explains little (R-squared about 0.08 at 90 days and 0.11 at 180 days). The first-day return has no predictive power '
                f'(coefficient {c180.coef:+.3f}, p={c180.p:.2f}). An initial specification that measured returns from the day-1 open suggested otherwise, but that effect was mechanical, since those returns include the day-1 move; '
                f'it disappears once returns are measured from day 5. The two variables that do register are first-day turnover (p={t180.p:.3f} at 180 days) and offer-price level (p={dprice.p:.3f} at 90 days only). '
                f'IPOs in the lowest turnover tercile held up ({pct(terc.loc["Low","median_excess_180d_after5"])} median excess) while the highest tercile lagged ({pct(terc.loc["High","median_excess_180d_after5"])}). '
                'With 75 observations and several variables tested, these should be treated as suggestive rather than proven.', B),
      img('report_fig3.png'), Paragraph('Figure 3. IPO activity against the market trend, and regression coefficients for excess return from day 5 to day 180.', CAP)]

s += [Paragraph('5. Implications for primary-market work', H1),
      Paragraph('These are interpretations of the evidence for discussion, not recommendations; the data lack issue size, subscription levels and valuation.', SM),
      bul('<b>Pricing discipline matters more than the first-day pop.</b> Open-trading issues gave back their early gains and then underperformed the market. Pricing aggressively to maximise a first-day pop did not translate into durable aftermarket support.'),
      bul('<b>Do not rely on a hot tape to time an issue.</b> Recent market strength at listing did not improve aftermarket outcomes in this sample, so timing advice should rest on investor demand and issuer fundamentals rather than index momentum alone. (The sample is small, so the test has limited power.)'),
      bul('<b>Separate market-structure effects from demand.</b> Since 2020 fixed-price listings and price limits mechanically stretch early returns, and the 2022\u201324 floor-price period froze the whole market. Benchmarks drawn from those years need adjusting before they are quoted to clients.'),
      bul('<b>Watch first-day trading intensity.</b> Unusually heavy first-day turnover was associated with weaker later returns, which could serve as a monitoring indicator for aftermarket support and stabilisation planning.'),
      bul('<b>Extend with deal-level data.</b> Adding offer prices, issue size, subscription multiples, sector and valuation multiples from prospectuses would allow a true underpricing and demand analysis.'),
      Paragraph('6. Limitations', H1),
      bul('No offer prices: the day-1 open stands in for the offer price, so results are returns against first-day price and not confirmed underpricing.'),
      bul(f'Prices are unadjusted for bonus shares, splits and rights; {n_flag} of {n_all} IPOs were flagged and excluded from long-horizon statistics (including them leaves the open-regime median 180-day return at about -17%). Small bonus issues below the 12% flag threshold may bias returns slightly downward. Returns exclude dividends.'),
      bul('Recent years have few IPOs (2 in 2023, 5 in 2024), and 2010\u201311 have few clean observations; per-year medians there are unreliable.'),
      bul('Fixed-price IPO gains reflect price-limit mechanics and should not be read as evidence of demand strength.'),
      bul('Driver regressions use 75 observations, explain little variance and test several variables, so the turnover and price effects are suggestive.'),
      Paragraph('7. Reproducibility', H1),
      Paragraph('The analysis is fully scripted in Python (pandas, numpy, matplotlib): step1_clean_and_ipo_sample.py (cleaning, date repair, IPO sample), step2_listing_day_performance.py, step3_post_listing_performance.py, '
                'step4_drivers_and_timing.py and step5_build_report.py (this document). Each script reads the previous step\u2019s output from the same folder.', B)]
doc.build(s)
print('built', P('DSE_IPO_Performance_Report.pdf'))