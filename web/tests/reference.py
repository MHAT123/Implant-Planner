"""Reference geometry and voxel values for the browser reader test (SimpleITK's reading)."""
import json, sys
import numpy as np, SimpleITK as sitk
img = sitk.ReadImage(sys.argv[1]); a = sitk.GetArrayFromImage(img)
rng = np.random.default_rng(1)
pts = [[int(rng.integers(n)) for n in a.shape[::-1]] for _ in range(200)]
M = (np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())).tolist()
print(json.dumps({"dims": list(img.GetSize()), "origin": list(img.GetOrigin()), "matrix": M, "pts": pts,
                  "vals": [int(a[k, j, i]) for i, j, k in pts], "sum": int(a.astype(np.int64).sum())}))
