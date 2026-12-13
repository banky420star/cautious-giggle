# JEV adaptive crypto research

This is an additive, offline research module for Cautious Giggle, not Giggle Desk.
No changes to Server_AGI, the broker, model council, live config or trading permissions.
No live order functionality. The actual JEV source on the external drive is not available here.

## Run
From repository root, with Python 3.10+:
    python -m unittest discover -s tests -p test_jev_crypto.py -v
    python -m Python.jev_crypto --csv BTC_M5.csv --interval 300 --cost-bps 4 --out btc-rules.json

CSV columns: time,open,high,low,close,volume; timezone-aware ISO timestamps for closed bars.
Export actual BTCUSDm/ETHUSDm bar history from the existing broker or cache; do not rename tick
volume to traded volume without recording the distinction. Gaps and duplicates fail validation.
4 bps per side is an example only; substitute broker-observed spread/commission/slippage.
Shorts are off by default. The optional --allow-short research flag assumes hypothetical short
availability and does not model financing, funding, margin liquidation, or borrow costs.

After explicit approval for sending market aggregates to OpenRouter and incurring charges, provide
the existing OPENROUTER_API_KEY in the local environment, never git, and use:
    python -m Python.jev_crypto --csv BTC_M5.csv --interval 300 --cost-bps 4 --allow-external-jev --max-calls 20 --out btc-jev.json

Exact existing model pinned to typesafe/jev-1.13 (resolved snapshot accepted). No substitution.
The decision endpoint shape follows the existing JEV integration; provider contract is not verified
against a live call here. Timeout or malformed reply means HOLD. Budget exhaustion means HOLD.
Protective stops do not rely on inference. Calls are sequential historical research only.

## Mechanics
Fixed EMA trend/pullback, rolling range compression breakout, sweep/reclaim and rolling VWAP
mean reversion. Single-symbol one-position replay. Opposite-direction disagreement means HOLD;
same-direction candidates have fixed deterministic ordering for the rules comparator. JEV can
only select a screened candidate or decline. There is no confidence-to-capital mapping.
Next-bar open entry, explicit per-side all-in costs, stop-first on ambiguous candles, adverse
gap-stop pricing, time exits, daily loss and observed drawdown halts. Defaults are proposed
research constraints (0.5% planned risk, 35% notional cap, 2% daily loss, 5% drawdown); gaps
can exceed limits. No live settings are overwritten.

## Acceptance before any integration
Compare flat, rule-only and individual strategies against JEV on exactly the same chronological
holdout, and rerun with frozen candidate rules on multiple forward windows. Include 2x cost
stress, true broker trading hours, partial fills, funding/swaps, and latency measured on the
target host. JEV's candidate coverage/budget must be comparable; a budget-limited run is not
an unbiased full-strategy test. No automatic promotion. Integrate a shadow-only council voter
after verified broker symbol metadata, model endpoint, and risk supervisor parity.
Order flow, funding/basis, pairs and cross-exchange arbitrage need additional data and are
not implemented by this OHLCV module. Gemma comparison, online model weighting and calibration
remain future work. This implementation is not evidence of profitability.
