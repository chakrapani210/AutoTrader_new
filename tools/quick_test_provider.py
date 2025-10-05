import datetime as dt
from data.yfinance_provider import YFinanceProvider

prov = YFinanceProvider(interval='1d', cache_enabled=True, cache_dir='data_cache', auto_adjust=True, retention_days=7)
start = dt.datetime.now() - dt.timedelta(days=3)
end = dt.datetime.now()
print('Fetching...')
res = prov.get_market_data(['TSLA'], start, end)
print('Keys:', list(res.keys()))
print('Rows:', len(res['TSLA']) if 'TSLA' in res and res['TSLA'] is not None else 'n/a')
print('Columns:', list(res['TSLA'].columns) if 'TSLA' in res and res['TSLA'] is not None else 'n/a')
print(res['TSLA'].head().to_string() if 'TSLA' in res and res['TSLA'] is not None else 'n/a')
