import argparse
import sys
from pathlib import Path
import pandas as pd
from typing import Dict, Tuple, Optional


def find_latest_pair(base: Path, symbol: str, interval: str, strategy: str | None = None) -> Optional[Tuple[Path, Path]]:
    # Find latest equity file by modified time; support optional strategy prefix
    if strategy:
        pattern = f"{strategy}_{symbol}_{interval}_*_equity.csv"
    else:
        pattern = f"{symbol}_{interval}_*_equity.csv"
    eq_files = sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not eq_files:
        return None
    eq = eq_files[0]
    trades = eq.with_name(eq.name.replace("_equity.csv", "_trades.csv"))
    return trades, eq


def compute_kpis(trades_path: Path, equity_path: Path) -> Dict[str, float]:
    eq = pd.read_csv(equity_path, parse_dates=[0])
    eq.rename(columns={eq.columns[0]: 'Time'}, inplace=True)
    start_eq = float(eq['Equity'].iloc[0])
    end_eq = float(eq['Equity'].iloc[-1])
    total_return = (end_eq - start_eq) / start_eq if start_eq else 0.0
    max_dd = float(pd.to_numeric(eq.get('DrawdownPct', pd.Series([0.0])), errors='coerce').max())

    kpis = {
        'trades': 0,
        'wins': 0,
        'win_rate': 0.0,
        'gross_pnl': 0.0,
        'commission': 0.0,
        'net_pnl': 0.0,
        'avg_trade_return': 0.0,
        'total_return': total_return,
        'max_drawdown': max_dd,
        'start_equity': start_eq,
        'end_equity': end_eq,
    }

    if trades_path.exists():
        tr = pd.read_csv(trades_path)
        if len(tr) > 0:
            # Parse numeric columns defensively
            tr['PnL'] = pd.to_numeric(tr['PnL'], errors='coerce').fillna(0.0)
            tr['Commission'] = pd.to_numeric(tr['Commission'], errors='coerce').fillna(0.0)
            tr['ReturnPct'] = pd.to_numeric(tr['ReturnPct'], errors='coerce').fillna(0.0)

            kpis['trades'] = int(len(tr))
            kpis['wins'] = int((tr['ReturnPct'] > 0).sum())
            kpis['win_rate'] = kpis['wins'] / kpis['trades'] if kpis['trades'] else 0.0
            kpis['gross_pnl'] = float(tr['PnL'].sum())
            kpis['commission'] = float(tr['Commission'].sum())
            kpis['net_pnl'] = kpis['gross_pnl'] - kpis['commission']
            kpis['avg_trade_return'] = float(tr['ReturnPct'].mean())

    return kpis


def main():
    ap = argparse.ArgumentParser(description='Summarize latest backtest KPIs per symbol')
    ap.add_argument('--symbols', required=True, help='Comma-separated list of symbols (e.g., TSLA,UCO,SCO)')
    ap.add_argument('--interval', default='15m', help='Interval string used in filenames (default: 15m)')
    ap.add_argument('--reports-dir', default=str(Path('reports') / 'backtests'), help='Directory containing backtest CSVs')
    ap.add_argument('--save-csv', action='store_true', help='Also save a summary CSV next to reports-dir')
    ap.add_argument('--strategies', default=None, help='Comma-separated strategies (prefix in filenames), e.g., LightGBM,DecisionTree,XGBoost')
    args = ap.parse_args()

    base = Path(args.reports_dir)
    if not base.exists():
        print(f"Reports dir not found: {base}", file=sys.stderr)
        sys.exit(1)

    symbols = [s.strip().upper() for s in args.symbols.split(',') if s.strip()]

    rows = []
    strategies = [s.strip() for s in (args.strategies.split(',') if args.strategies else []) if s.strip()]
    if strategies:
        # Summarize per strategy prefix
        for strat in strategies:
            for sym in symbols:
                pair = find_latest_pair(base, sym, args.interval, strategy=strat)
                if not pair:
                    print(f"[WARN] No backtest CSVs found for {strat}:{sym} {args.interval}")
                    continue
                trades_path, equity_path = pair
                kpis = compute_kpis(trades_path, equity_path)
                kpis_row = {
                    'strategy': strat,
                    'symbol': sym,
                    'interval': args.interval,
                    'trades_csv': trades_path.name,
                    'equity_csv': equity_path.name,
                    **kpis,
                }
                rows.append(kpis_row)
    else:
        for sym in symbols:
            pair = find_latest_pair(base, sym, args.interval)
            if not pair:
                print(f"[WARN] No backtest CSVs found for {sym} {args.interval}")
                continue
            trades_path, equity_path = pair
            kpis = compute_kpis(trades_path, equity_path)
            kpis_row = {
                'symbol': sym,
                'interval': args.interval,
                'trades_csv': trades_path.name,
                'equity_csv': equity_path.name,
                **kpis,
            }
            rows.append(kpis_row)

    if not rows:
        print("No results.")
        return

    df = pd.DataFrame(rows)
    # Pretty print
    base_cols = ['symbol','interval','trades','win_rate','net_pnl','total_return','max_drawdown','start_equity','end_equity']
    cols = (['strategy'] + base_cols) if strategies else base_cols
    # Fill missing columns if any
    for c in cols:
        if c not in df.columns:
            df[c] = None
    # Format
    out = df[cols].copy()
    out['win_rate'] = (out['win_rate'] * 100).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "-")
    out['total_return'] = (out['total_return'] * 100).map(lambda v: f"{v:.3f}%" if pd.notna(v) else "-")
    out['max_drawdown'] = (out['max_drawdown'] * 100).map(lambda v: f"{v:.3f}%" if pd.notna(v) else "-")
    out['net_pnl'] = out['net_pnl'].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "-")
    out['start_equity'] = out['start_equity'].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "-")
    out['end_equity'] = out['end_equity'].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "-")

    print(out.to_string(index=False))

    if args.save_csv:
        summary_name = f"comparison_{args.interval}.csv" if strategies else f"summary_{args.interval}.csv"
        summary_path = base / summary_name
        df.to_csv(summary_path, index=False)
        print(f"\n[SUMMARY SAVED] {summary_path}")


if __name__ == '__main__':
    main()
