| | same-driver Float64 | mixed |
|---|---|---|
| wall (ms) | 744.5 | 1000.2 |
| BLAS kernels (ms) | 297.2 | 236.6 |
| conversion kernels (ms) | 0.0 | 15.4 |
| copy kernels, Julia (ms) | 0.4 | 0.4 |
| other kernels (ms) | 6.2 | 7.7 |
| device-to-device copies (ms) | 0.0 | 0.0 |
| host-to-device and device-to-host (ms) | 1.2 | 1.2 |
| memsets (ms) | 0.0 | 0.0 |
| GPU busy, union (ms) | 304.9 | 261.3 |
| GPU idle = wall - busy (ms) | 439.6 | 738.9 |
| first to last GPU activity (ms) | 739.4 | 980.2 |
| kernel launches | 9161 | 9777 |
| BLAS / conversion / copy / other launches | 8392 / 0 / 257 / 512 | 8392 / 554 / 257 / 574 |
| median gap between consecutive kernels (us) | 1.4 | 4.7 |
| kernels overlapping the previous one | 0 | 0 |
| gaps under 10 us: count, total (ms) | 6785, 15.5 | 6375, 17.4 |
| gaps 10 us to 1 ms: count, total (ms) | 2308, 252.8 | 3274, 404.5 |
| gaps over 1 ms: count, total (ms) | 67, 167.4 | 127, 298.2 |
| largest gap (ms) | 14.2 | 22.9 |
| unclassified kernel names | partial_mapreduce_grid(identity, _, Float64, CartesianIndice, partial_mapreduce_grid(norm_sqr, _, Float64, CartesianIndice | gpu__mp_tri_update_kernel_(CompilerMetadata<DynamicSize, Dyn, partial_mapreduce_grid(identity, _, Float64, CartesianIndice, partial_mapreduce_grid(norm_sqr, _, Float64, CartesianIndice |
