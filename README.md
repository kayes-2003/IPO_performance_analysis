# DSE IPO Performance Analysis

Analysis of 161 IPOs on the Dhaka Stock Exchange (2009-2024) using daily OHLCV data: listing-day behaviour,
aftermarket returns vs. the market, market timing and drivers of performance.

**Full write-up:** [`DSE_IPO_Performance_Report.pdf`](DSE_IPO_Performance_Report.pdf)

## Key findings
- Two listing regimes: free first-day trading (mostly 2009-19) vs. fixed-price first day (2020 onwards).
- Open-trading IPOs: median day-1 return +4.6%, but about -17% vs. the market by day 180 (only 37% beat the market).
- Fixed-price IPOs: median +45% by day 5 and +126% by day 90, largely driven by price-limit mechanics.
- Market conditions at listing and the first-day pop did not predict aftermarket returns; heavy first-day turnover was weakly linked to underperformance.

## Data note
The raw file had day/month-swapped dates for 2006 to mid-2022; `step1` repairs them (weekday validity + price continuity).
There are no offer prices, so the day-1 open is used as an offer-price proxy. Prices are unadjusted for bonus/splits.

## How to run
Place `DSE_Data.csv` in this folder, then:
```
pip install pandas numpy matplotlib reportlab
python step1_clean_and_ipo_sample.py
python step2_listing_day_performance.py
python step3_post_listing_performance.py
python step4_drivers_and_timing.py
python step5_build_report.py
```
The raw and cleaned data files are git-ignored because of their size.
