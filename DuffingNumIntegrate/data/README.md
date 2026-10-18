# Accepted data are distributed separately

Generated datasets are excluded from Git under the repository's contribution
policy. This checkout contains the application and complete numerical engine,
not a fresh acceptance of newly generated data.

To use the existing accepted pilot, copy the entire `data/accepted-pilot` folder
from your original DuffingNumIntegrate distribution into this `data` directory.
Do not rename or edit its internal files. Windows File Explorer is sufficient.
The resulting path must be `data/accepted-pilot/ACCEPTED.json`.

The accepted `manifest.json` SHA-256 is:

```
3eae4bc4ba0b4b74098a80e657a041c813a20c63ef8e6135c5677607cb1adb3e
```

After starting the application, use **Check all original data** to verify the
matching acceptance record and all five stored numerical-data checksums. Check
all original files before treating a transferred distribution as intact.

The original pilot has 32 cases and 1,378 paired windows. Raw tails are not
qualified training examples. New Linux-generated output requires its own full
acceptance checks; Docker packaging alone is not scientific validation.

If you do not have the accepted data, the larger solver edition can generate a
new pilot under its documented prerequisites. It cannot use or export the old
pilot until that data has been restored. The guide remains available offline.
