Results on 60 real hand-held phone brackets (MEFLUT test set).

| method | MEF-SSIM mean | median | best on # scenes | blown-out pixels | crushed pixels | seconds / scene |
|---|---|---|---|---|---|---|
| best single | 0.939 | 0.957 | 33 | 4.34 % | 0.12 % | 0.0 |
| mertens | 0.943 | 0.949 | 27 | 0.68 % | 1.22 % | 0.1 |
| merge+reinhard | 0.861 | 0.879 | 0 | 0.75 % | 0.21 % | 0.3 |
| merge+durand | 0.790 | 0.813 | 0 | 0.82 % | 0.00 % | 7.3 |
| merge+durand, aligned + deghost | 0.764 | 0.796 | 0 | 0.82 % | 0.00 % | 8.1 |

High-contrast scenes only (31 scenes where the best single frame clips > 2 % of pixels):

| method | MEF-SSIM mean | clipped pixels |
|---|---|---|
| best single | 0.922 | 7.92 % |
| mertens | 0.943 | 2.94 % |
| merge+reinhard | 0.835 | 1.38 % |
| merge+durand | 0.760 | 0.89 % |
| merge+durand, aligned + deghost | 0.724 | 0.91 % |
