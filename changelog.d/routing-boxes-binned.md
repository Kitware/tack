### Fixed

- Routing points over many blocks (`tack.communication.Routing`, under `probe`,
  `advect` and `streamlines` over pieces, and ghost exchange by positions) no
  longer costs time per box or per block for every block that asks:
  - the blocks' boxes are binned once a call and every block's points tested
    against them at once; it looped in Python over every rank's boxes for each
    block that asked (about 0.8 s a block over AMR-Wind's 15,598 boxes, 60 ms
    over 1,000), every round of a particle trace, however many ranks shared the
    blocks;
  - a block that receives nothing no longer scans every block's points to shape
    its empty result.
- `advect` and `streamlines` over pieces skip the pieces holding no particles in
  a round: no messages, no empty particle states. AMR-Wind's 1000 streamlines of
  200 steps over its boxes as pieces: 63.6 s, where they ran past 40 minutes.
- `Routing` no longer drops a point on the upper face of the blocks' boxes when
  they reach far below it (from -1e12, say): the grid's upper corner, found as
  its origin plus its extent, rounded below the face.
