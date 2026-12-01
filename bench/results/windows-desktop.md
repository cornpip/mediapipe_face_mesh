# Windows desktop

- Chip and OS build: not recorded

Newest run first.

## 3.4.0-wip, 2026-11-30: rebuilt runtime

Debug build, `bench_test`. The DLL shipped up to 3.3.0 and the one rebuilt
for 3.4.0 were run on the same machine. Median ms per call over several
runs:

| config | 3.3.0 DLL | rebuilt DLL |
| --- | --- | --- |
| single image, cpu, v1 | 16.8 | 3.7 |
| single image, cpu, attention | 19.0 | 4.6 |
| single image, cpu, v2 | 36.9 | 6.7 |
| single image, xnnpack, v1 | 4.2 | 4.0 |
| single image, xnnpack, v2 | 6.8 | 6.8 |
| streaming, cpu, v2 | 28.8 | 5.2 |
| streaming, xnnpack, v2 | 4.9 | 4.4 |

xnnpack is unchanged. cpu now runs at the speed of xnnpack, so the
recommendation in the 2.9.0-wip entry below no longer applies. The cause
was not traced. The numbers moved between runs when the machine was busy,
most of all the cpu column of the 3.3.0 DLL, but never by enough to close
the gap.

## 2.9.0-wip, 2026-09-01: delegates

Debug build, `multiface_profile_test`. The bundled dll's cpu path runs the
mesh models 4~5x slower than xnnpack (ms per pass):

| model | cpu | xnnpack |
| --- | --- | --- |
| v1 | 6.5 | 1.7 |
| attention | 8.1 | 2.3 |
| v2 | 19.0 | 3.6 |

The example and README recommended xnnpack there at the time.
