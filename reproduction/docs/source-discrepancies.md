# Released artifacts and README discrepancies

The official Drive folders include their own four-line CSV evaluation summaries.
Unmodified numeric contents are retained as `results/author-tiny.csv` and
`results/author-base.csv` (line endings normalized).

1. The SVTRv2 README appears to interchange IC13 and IIIT5k numbers. The released
   Tiny CSV and this run both give approximately IC13=98.016%, IIIT5k=98.600%;
   Base gives IC13=98.716%, IIIT5k=99.200%. The README table places those pairs in
   the opposite columns. This repository reports scores by actual LMDB name.
2. Tiny's README OST score is 71.4%, whereas the CSV shipped WITH the downloaded
   Tiny checkpoint gives weak=76.3245%, heavy=58.1954%, mean=67.2599%. This run gives
   weak=76.6556%, heavy=58.6507%, mean=67.6531%. Thus the released checkpoint's own
   results already differ materially from the README's 71.4%; that README value
   is not a reproduced result here. Base OST is 80.0290% in its CSV and 80.0704%
   in this run.
3. Current OpenOCR preprocessing and the Blackwell-compatible runtime differ from
   the original experiment environment. Common mean accuracy differs from the
   shipped CSV by -0.0258 points for Tiny and +0.0258 points for Base. Union14M mean
   differs by about -0.134 points for Tiny and +0.026 points for Base. Raw reports
   and exact sample counts are retained; no official number is substituted for a
   measured result.

These checks validate the released Base/Tiny models as an experimental platform;
they do not establish an exact reproduction of every result in the paper.
