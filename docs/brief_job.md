# Gold Desk morning brief: job instructions

This is the procedure the scheduled weekday run follows (07:12 UK). It writes one
document into the Gold Desk terminal: https://claude.ai/artifact/Qfckyd2kRNkVhWjjZU92ja

## Steps

1. Install the tools: `pip install -q pandas numpy matplotlib yfinance`.
2. Compute the map: `python scripts/morning_brief.py /tmp/map.json`. It prints JSON from
   COMEX gold futures (Yahoo GC=F): trend, yesterday's value area, previous highs and
   lows, graded zones, unfilled gaps. If Yahoo fails, retry once after a minute; if it
   still fails, write the brief without `map` and say so in `watch`.
3. Research with web search (standard mode first, extended only if thin):
   - today's and this week's US economic calendar (CPI, PPI, payrolls, ISM, JOLTS,
     retail sales, PCE, GDP, jobless claims, Fed speakers, FOMC), with Eastern times;
   - what moved gold in the last 24 hours and what is driving it this week (Fed
     expectations, dollar, yields, geopolitics and trade, central-bank buying);
   - prefer Reuters, Bloomberg, CNBC, the Fed, BLS, CME FedWatch, the World Gold
     Council, Kitco, FXStreet, Investing.com.
   Only state what a result actually says. Link each driver to the page it came from.
   Page fetching may be blocked by the network; if you only saw search summaries, say
   so in `watch`.
4. Write the brief as JSON in the schema below and save it with the ArtifactData tool:
   `action: "set"`, `url: "https://claude.ai/artifact/Qfckyd2kRNkVhWjjZU92ja"`,
   `collection: "data/brief/days"`, `doc_id: "<today, YYYY-MM-DD in UK time>"`,
   `file_path: <the JSON file>`. Never write anywhere else in that artifact (the
   `data/users/...` paths are the user's private journal).
5. Reply with a three-line summary: bias, the key event times in UK time, the main level.

## Writing rules

- The user is in the UK: every time in text is UK time first, New York in brackets.
  `time_utc` fields are ISO UTC strings.
- Prices in text are COMEX futures, labelled as such; the terminal converts them.
- Plain, specific sentences. No hype, no certainty about direction. Research, not advice.
- The strategy this supports: entries only 09:00 to 12:00 New York (usually 14:00 to
  17:00 UK); Rule A (pullback to a graded zone with the 4h trend) on range days, Rule B
  (breakout retest of the noise band, take profit 2R) on trend days; risk 0.75%; stop
  after 2 losses; half off at +1R. Scenarios must fit these rules, with entry, stop and
  target taken from the map's levels.
- Conviction: 3 only when daily trend, 4h trend and the macro story all agree; 1 when
  they conflict or a top-tier release (CPI, payrolls, FOMC) lands in the window.
- Scenarios drive the terminal's live setup cards, so every scenario needs numeric
  `zone_low`, `zone_high`, `entry_price`, `stop_price` and `target_price` in futures
  prices, taken from the map's levels (zones, value area, highs and lows). The stop
  sits beyond the zone, the target at the next real level. `news_refs` lists the
  drivers (N1 = first item in `drivers`) the scenario leans on. Two or three scenarios:
  the preferred one with the bias, one for the opposite break, and one counter-trend
  idea only if a strong level justifies it.

## Schema (data/brief/days/<YYYY-MM-DD>)

```json
{
  "date": "YYYY-MM-DD",
  "generated_at": "ISO UTC",
  "data_as_of": "ISO UTC, from map.as_of",
  "bias": {"direction": "bearish|bullish|neutral", "conviction": 1, "headline": "one line",
           "reasoning": "2-3 sentences"},
  "day_type": "one sentence: open vs yesterday's value area and what that implies",
  "calendar": [{"time_utc": "ISO UTC", "title": "US CPI (Nov)", "impact": "high|medium|low",
                "note": "forecast/prior and the no-trade window in UK time"}],
  "structure": ["4-6 short paragraphs: big picture, short term, yesterday's auction,
                 levels above, levels below, volatility"],
  "scenarios": [{"name": "", "side": "long|short",
                 "zone_low": 0.0, "zone_high": 0.0, "entry_price": 0.0, "stop_price": 0.0,
                 "target_price": 0.0, "news_refs": ["N1"],
                 "if": "the trigger, in plain words", "then": "what to do",
                 "entry": "text version", "stop": "text version", "target": "text version"}],
  "drivers": [{"title": "", "detail": "", "effect": "bullish|bearish|mixed",
               "source": "publisher", "url": "https://..."}],
  "watch": ["warnings: event times, this week's top-tier events, data caveats"],
  "map": { "...": "the JSON from scripts/morning_brief.py, unchanged" }
}
```
