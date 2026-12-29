# Palisade Volunteer

## Want to help build the Stockfish of Quoridor? Come join us!

Chess has Stockfish and Leela Chess Zero: free engines made strong by their communities. **Palisade** aims to become that for Quoridor, and it needs your help.

You don't have to be a programmer or a strong player:

- **Lend computing power.** Run this small Windows program. Your PC plays engine-vs-engine games, and Palisade learns from them.
- **Test it.** Tell us what works and what doesn't on your PC.
- **Share ideas.** Know Quoridor well, or know about engines? [Open an issue](../../issues) and tell us.

Every position counts, even from an old laptop.

**[Download the latest version](../../releases/latest)** (beta, 64-bit Windows 10 or 11)

## How to use it
1. Download `palisade-volunteer.zip` and unzip it.
2. Double-click `PALISADE.bat`.
3. Type a nickname and choose how much of your PC it may use: 25, 50, 75, 100%, or any number from 5 to 100.

When you see an `uploaded` line, it works. To stop, close the window. To uninstall, delete the folder. It never starts by itself.

- It plays engine-vs-engine games on your own PC and doesn't connect to any game site.
- A graphics card helps but isn't required. On a laptop, keep it plugged in and use 25% or 50%.
- The program isn't code-signed, so Windows may show a warning.
- Only run it on a PC you own or have permission to use. It uses electricity and warms up your PC.

## Privacy
It sends the computed positions, the move evaluations and the nickname you type, nothing else from your PC. The data goes to a Google Drive folder, so Google sees your IP address.

## Volunteer contest: January 1 – March 31, 2027
If at least 10 people contribute 1,000 or more accepted positions each, the top three contributors win:

| Place | Prize |
|---|---|
| 1 | 10,000 HUF (about $29) |
| 2 | 5,000 HUF (about $15) |
| 3 | 2,500 HUF (about $7) |

Prizes are paid in USD through Revolut after the contest ends, at that day's exchange rate.

- Only accepted positions uploaded between January 1 and March 31, 2027 (Budapest time) count.
- One nickname per person, and one prize per Revolut account.
- Uploads are checked. Copied, fake or weakened data doesn't count, and cheaters are disqualified.
- In a tie, whoever reached the score first wins.

## For developers
The engine is open source (GPL-3.0). It is written in Rust: a Monte Carlo tree search guided by a small neural network, plus a classic alpha-beta search. It runs natively and as WebAssembly.

You need [Rust](https://rustup.rs) and Git. From the main folder:

```
cd engine
cargo test --release
cargo build --release
cd ..
```

**Run it.** Set `CNN=engine/nets/palisade.qcn` as an environment variable, then start `engine/target/release/qcli mcts 800 32 2.2` (visits per move, batch size, exploration). Set `FPU=0.45` too: it is our strongest tested setting. The engine reads commands from standard input:

```
go <ms> <pawn0> <pawn1> <walls0> <walls1> <side to move> <horizontal walls> <vertical walls>
```

From the starting position, `go 600000 4 76 10 10 0 0 0` answers `bestmove e2 ...`. Cells are numbered 0-80 (`row * 9 + column`, a1 = 0). Walls are 64-bit masks (`row * 8 + column` of the bottom-left cell).

**Test an idea.** `tools/engine-match.mjs` (needs Node.js) plays two engines or two settings against each other, from random openings with sides swapped. Any engine that speaks the protocol above can play. The usage is at the top of the file.

**Send an improvement.** Open a pull request with the match result. We only accept playing-strength changes that win in testing: the 95% interval of the result has to be above zero.

The program that generates training data for volunteers will be published after the contest, to make cheating harder.

## Credits
The training network is based on [Claustrophobia](https://github.com/Plaaasma/Claustrophobia) by Plaaasma (MIT license). The licenses of all bundled software are inside the zip.

Questions or problems? Open an [issue](../../issues).
