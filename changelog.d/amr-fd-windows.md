### Changed

- `finite_differences` of an `AMRDataSet` at orders 4 and 6, and order 2's second
  derivatives, grows a few boxes at a time into a scratch of about 10 MB and takes
  their stencils from it, rather than finding a neighbour anew at every read
  outside a box (#752): the same values, bit for bit. On AMR-Wind over 4 ranks,
  once compiled, order 4's second derivatives take 7.1 s rather than 16.6 s
  reading in place (11.9 s on grown boxes, before #718's D5), order 6's 9.5 s
  rather than 29.2 s (18.6 s), for 9 MB more a rank at the peak. Their kernels
  compile faster too: a first call for the second derivatives of a point field at
  order 2 goes from 27 s to 2.5 s on the CPU.
