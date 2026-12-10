# Direct Mahalanobis-cost student — result

The cost is fitted to the teacher plan on the 512-point fit split (plan-match held-out top1 0.074 / 0.100 /
0.072 for seeds 0 / 3 / 4), frozen, and then used in the ordinary OT-CFM batch loop. This is a direct flow
evaluation: exact OT on the learned Mahalanobis cost, 10k CFM steps, batch 256, NFE 1/2/5/10/50.

| NFE | seed 0: mah − L2 | seed 3 | seed 4 | mean | 2 sd | better |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +0.0019 | +0.0046 | +0.0005 | +0.0023 | 0.0042 | 0/3 |
| 2 | −0.0032 | −0.0009 | +0.0006 | −0.0012 | 0.0038 | 2/3 |
| 5 | −0.0024 | −0.0020 | +0.0024 | −0.0007 | 0.0054 | 2/3 |
| 10 | −0.0033 | −0.0018 | +0.0026 | −0.0008 | 0.0061 | 2/3 |
| 50 | −0.0032 | −0.0016 | +0.0026 | −0.0007 | 0.0060 | 2/3 |

There is no robust improvement: NFE 1 is worse on all three seeds, NFE 2/5/10 are better on 2/3 but never
beyond 2 sd, and seed 4 reverses the NFE 5/10 direction. The teacher+student total compute is also larger than
the L2 control (teacher 10k + student 10k vs 10k), so the equal-compute comparison is worse.

The plan-match table was not the flow metric; this direct student run is. It confirms the user's point that a
cost can fail to match the teacher plan while still changing the flow, but the change is not a robust win.
