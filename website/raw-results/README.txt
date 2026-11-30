Twelve RAW negative evaluation

The DNGs are retained in ../dng beside this report in the original evaluation workspace.
They are intentionally excluded from this small results package. selection.json records
the official URLs, byte sizes, and published SHA-256 checksums (6.68 GB total).

To reproduce, put selection.json, download.py, evaluate_raw.py, and create_probe.py in
one directory. Install the application's requirements. Run download.py. References
must be present at the paths in selection.json; adjust those paths if moving machines.
Then run evaluate_raw.py --repo /path/to/cs566-autoneg --darktable /path/to/darktable-cli.
Use darktable 5.6.2 and the application source hashes recorded in selection.json.
Results are written into a results subdirectory. The current app code was not changed.

The report contains all twelve conversions, seven methods, fixed-registration scores,
and 36 native-crop restoration checks. See environment.json and manifest.json for exact
settings and commands. Crops are not full-native-frame benchmarks. References are
approximate. Calibration and processing settings were not tuned on these results.
