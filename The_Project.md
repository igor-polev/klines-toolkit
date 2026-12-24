# The Goal

A set of bots that can autonomously trade on crypto markets like Binance or Bybit.

# The Approach

Implement specific trading strategies, namely so-called "scalping" strategies.

# Implementation Steps

1. Collect a large amount of trading history data.
2. Process this data to detect specific scalping trading cases.
3. Prepare datasets for several neural networks training:
    - trading case detection;
    - trading position opening;
    - trading position closing.
4. Train these neural networks, implement trading bots using these neural networks.

# The Current State

First variant of the trading data collection and trading cases detection was implemented.

# The Main Issue

Detected trading cases shows poor resultativity, which means that detection algorithm does not do much in comparison with random choice.
