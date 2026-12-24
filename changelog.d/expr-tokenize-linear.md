### Fixed

- `tack.expr` splits an expression into tokens in time linear in its length; it
  copied the rest of the text at each token.
