### Added

- `tack.communication`: `Blocks.exchange(outgoing, sources=)` exchanges between
  known partners without a collective over every rank, and `Blocks.arrivals`
  yields each message as it arrives; `Blocks.flag` gives a `Flag` one rank
  raises for every rank (a press that stops work), and `Blocks.until_all` a
  barrier that keeps polling. Host buffers between partners are kept from one
  exchange to the next (#700).
