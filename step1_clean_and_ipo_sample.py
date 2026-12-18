"""
Step 1 - DSE data cleaning + IPO sample construction
Input : DSE_Data.csv  (Trading_Code, Date, Open, High, Low, Close, Volume)
Output: dse_clean.csv.gz  (repaired daily panel)
        ipo_sample.csv    (one row per IPO with listing-day data and flags)
"""
import re, os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))   # folder containing this script
RAW = os.path.join(HERE, 'DSE_Data.csv')             # put DSE_Data.csv in the same folder
OUT = HERE + os.sep

# ------------------------------------------------------------------ 1. DATE REPAIR
raw = pd.read_csv(RAW, parse_dates=['Date'])
raw = raw.drop_duplicates().reset_index(drop=True)           # exact duplicate rows
y, m, d = raw.Date.dt.year, raw.Date.dt.month, raw.Date.dt.day

# Dates with day<=12 were day/month-swapped in the source for 2006 - mid-2022.
amb = (d <= 12) & (d != m) & (y >= 2006) & (y <= 2022)
raw['cand_sw'] = pd.to_datetime(dict(year=y, month=d.clip(upper=12), day=m), errors='coerce')
A = raw.loc[amb].copy()
valid = {6, 0, 1, 2, 3}                                      # DSE trades Sun-Thu
vA = A.Date.dt.dayofweek.isin(valid); vB = A.cand_sw.dt.dayofweek.isin(valid)

# price-continuity score vs unambiguous rows of the same ticker
ref = raw.loc[~amb & (raw.Close > 0), ['Trading_Code', 'Date', 'Close']].rename(
    columns={'Date': 'rd', 'Close': 'rc'}).sort_values('rd')
def cont(col):
    a = A[['Trading_Code', col, 'Close']].rename(columns={col: 'cd'}).dropna(subset=['cd'])
    a['idx'] = a.index; a = a.sort_values('cd')
    mg = pd.merge_asof(a, ref, left_on='cd', right_on='rd', by='Trading_Code',
                       direction='nearest', tolerance=pd.Timedelta(days=7))
    return pd.Series(np.abs(np.log(mg.Close.replace(0, np.nan) / mg.rc)).values, index=mg.idx).reindex(A.index)
sA, sB = cont('Date'), cont('cand_sw')

T = pd.Timestamp('2022-08-01')           # swapping stops: real dates after ~Jul-2022 are clean
yr = A.Date.dt.year
sw = pd.Series(np.nan, index=A.index)
sw[(yr <= 2021) | ((yr == 2022) & (A.Date < T))] = 1.0       # always swapped
z = sw.isna(); sw[z & (A.cand_sw >= T)] = 0.0
z = sw.isna(); sw[z & vB & ~vA] = 1.0; sw[z & vA & ~vB] = 0.0
z = sw.isna(); c = z & sA.notna() & sB.notna(); sw[c] = (sB[c] < sA[c]).astype(float)
sw = sw.fillna(0.0)

raw['Date_fixed'] = raw.Date
raw.loc[A.index[sw == 1], 'Date_fixed'] = raw.loc[A.index[sw == 1], 'cand_sw']
df = raw[['Trading_Code', 'Date_fixed', 'Open', 'High', 'Low', 'Close', 'Volume']].rename(
    columns={'Date_fixed': 'Date'})
df = (df.sort_values(['Trading_Code', 'Date', 'Volume'])
        .drop_duplicates(['Trading_Code', 'Date'], keep='last').reset_index(drop=True))
df.to_csv(OUT + 'dse_clean.csv.gz', index=False)

# ------------------------------------------------------------------ 2. LISTING TABLE
tr = df[(df.Volume > 0) & (df.Open > 0) & (df.Close > 0)]
s = pd.concat([df.groupby('Trading_Code').Date.min().rename('first_row'),
               df.groupby('Trading_Code').Date.max().rename('last_row'),
               tr.groupby('Trading_Code').Date.min().rename('listing_date'),
               tr.groupby('Trading_Code').Date.count().rename('n_trading_days')], axis=1).reset_index()

def itype(c):
    if c in ('DSEX', 'DS30', 'DSES'): return 'Index'
    if re.search(r'BOND$|^DEB|SUKUK|1PB$', c): return 'Bond/Debenture'
    if re.search(r'MF\d*$|MF1|IMF$|1STMF|GLDNJMF|TRUSTB1MF|PRIME1ICBA|RELIANCE1|GRAMEENS2|ICBAMCL|SEMLLECMF|'
                 r'SEMLIBBLSF|SEMLFBSLGF|VAMLRBBF|VAMLBDMF1|FBFIF|CAPITECGBF|ATCSLGF|ICB1STNRB|ICB2NDNRB|'
                 r'ICB3RDNRB|ICBSONALI1|ICBAGRANI1|ICBEPMF1S1|AIBL1STIMF|EBLNRBMF|PHPMF1|IFILISLMF1', c): return 'Fund'
    return 'Equity'
s['type'] = s.Trading_Code.map(itype)

fday = tr.sort_values('Date').groupby('Trading_Code').head(1).set_index('Trading_Code')
lastday = df.sort_values('Date').groupby('Trading_Code').tail(1).set_index('Trading_Code')

# ------------------------------------------------------------------ 3. IPO FILTERS
ipo = s[(s.type == 'Equity') & (s.listing_date >= '2008-01-01')].copy()
ipo['flag_short_history'] = ipo.n_trading_days < 60

# batch artifact: 4+ tickers sharing the exact same first date
ipo['flag_batch_entry'] = ipo.groupby('listing_date').Trading_Code.transform('count') >= 4

# ticker rename: an old ticker stops <=10 days before and price carries over (mutual 1-to-1 match)
old = s[(s.last_row < '2025-04-01') & (s.n_trading_days >= 250)]
pairs = []
for _, r in ipo.iterrows():
    cand = old[(old.last_row < r.listing_date) & (old.last_row >= r.listing_date - pd.Timedelta(days=10))
               & (old.Trading_Code != r.Trading_Code)]
    for _, o in cand.iterrows():
        if abs(np.log(fday.loc[r.Trading_Code, 'Open'] / lastday.loc[o.Trading_Code, 'Close'])) < 0.12:
            pairs.append((r.Trading_Code, o.Trading_Code))
pp = pd.DataFrame(pairs, columns=['new', 'old'])
if len(pp):
    pp = pp[(pp.groupby('new').old.transform('count') == 1) & (pp.groupby('old').new.transform('count') == 1)]
ipo['rename_of'] = ipo.Trading_Code.map(dict(zip(pp.new, pp.old)))
ipo['flag_rename'] = ipo.rename_of.notna()

ipo['include'] = ~(ipo.flag_short_history | ipo.flag_batch_entry | ipo.flag_rename)
ipo['listing_year'] = ipo.listing_date.dt.year
ipo['still_listed'] = ipo.last_row >= '2025-04-01'
for col, src in [('day1_open', 'Open'), ('day1_high', 'High'), ('day1_low', 'Low'),
                 ('day1_close', 'Close'), ('day1_volume', 'Volume')]:
    ipo[col] = ipo.Trading_Code.map(fday[src])
ipo = ipo.sort_values('listing_date')
ipo.drop(columns=['type']).to_csv(OUT + 'ipo_sample.csv', index=False)

# ------------------------------------------------------------------ 4. REPORT
print('rows in clean panel:', len(df), '| tickers:', df.Trading_Code.nunique())
print('candidates:', len(ipo), '| included:', int(ipo.include.sum()))
print(ipo[['flag_short_history', 'flag_batch_entry', 'flag_rename']].sum().to_dict())
print(ipo.groupby('listing_year').include.agg(['size', 'sum']).rename(columns={'size': 'candidates', 'sum': 'included'}).T.to_string())
print(ipo[~ipo.include][['Trading_Code', 'listing_date', 'n_trading_days', 'flag_short_history',
                         'flag_batch_entry', 'rename_of']].to_string())