# Measure time spent holding a losing position

Use the orders engine or set `weight_execution="orders"` on a weight strategy. After the run, read one row per uninterrupted long or short position.

```python
episodes = strategy.position_loss_duration()
print(episodes.sort_values("longest_loss_streak", ascending=False).head())
print(episodes.loc[episodes["open_at_end"]])
```

At each session close, compare the market price with the remaining position's average entry cost. The basis includes commissions paid to establish that quantity. It excludes hypothetical liquidation fees and separately paid cash dividends. Keep fills and marks on a consistent corporate-action basis. An addition changes the weighted average. A partial exit leaves the remaining unit basis unchanged. A reversal ends one episode and starts another.

The output counts observed trading sessions, missing sessions, all loss sessions, and the longest observed loss streak. Missing marks interrupt the streak. A position closed before the session mark has no observation for that close. The final row for an open position carries an open flag. Session-close data cannot measure intraday loss duration.

## Sandbox results

The focused test covered a long addition, partial sale, reversal into a short, and a missing mark. The long had three loss sessions and a longest observed streak of two. The open short had two loss sessions.

A separate replay used the [two-stock strategy](cash-yield.md) with orders filled at the close. Its 281 fills produced 21 position episodes. Two remained open. AAPL had 11 loss sessions across its episodes and ABBV had seven. The longest observed streak was two sessions for each stock. These counts describe the holding experience. They do not measure the size of a loss.

Run `python -m pytest -q tests/test_position_loss_duration.py`.
