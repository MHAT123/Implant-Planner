# Open dental test data

`tools/fetch_datasets.py` downloads open dental datasets into `data/<id>/` so the planner
can be tested on real scans. It only uses the Python standard library (3.10+).

```
python tools/fetch_datasets.py --list
python tools/fetch_datasets.py slicer-cbct-dental-surgery
python tools/fetch_datasets.py dentex                 # validation split only (150 MB)
python tools/fetch_datasets.py dentex --all-files     # everything (11.1 GB)
python tools/fetch_datasets.py toothfairy2            # manual: prints steps, exit code 2
```

`data/` holds patient-derived images. Do not commit it.

## What the script does

- **Direct datasets.** Downloads each file and resumes a broken download with an HTTP
  Range request. A file that is already present with the right checksum is skipped.
  - Slicer files have a SHA-256 in their URL.
  - For Zenodo datasets, the script reads the file list and MD5 checksums at run time from
    `https://zenodo.org/api/records/<id>`, so file names are not hard-coded.
  - A checksum mismatch deletes the file and exits 1.
- **Archives.** Archives are extracted to `data/<id>/extracted/<archive name>/`. Extraction
  refuses absolute paths, `..` members, drive letters, symlinks and device entries. A stamp
  file stops the archive from being extracted again.
- **Manual datasets** (registration needed). The script prints the steps and the expected
  layout and exits with code **2**. After you put the files there, run the same command
  again: it indexes them and exits 0.
- **`MANIFEST.json`** lists every file under `data/<id>/`, sorted, with its size and
  SHA-256. Two runs that agree on it used the same bytes.
- **`cases.json`** (CBCT datasets only) is a sorted list of
  `{"case", "image", "labels", "label_map"}`, with paths relative to `data/<id>/`.
  `label_map` maps the dataset's label value to ours. A value that is left out maps to
  background. `--max-cases N` keeps only the first N cases.
- **User-Agent** is `implant-planner-fetch/1.0`. No personal information is sent.

Our label values: **1 maxilla, 2 mandible, 3 upper teeth, 4 lower teeth,
5 mandibular canal**.

### How cases are found (best effort)

1. **nnU-Net layout** (ToothFairy2/3): `imagesTr|imagesTs/<case>_0000.<ext>` is paired with
   `labelsTr|labelsTs/<case>.<ext>`. The label map is built from the label names in
   `dataset.json` (the first one found) with these rules:
   - "Lower Jawbone" or "mandible" → 2
   - "Upper Jawbone" or "maxilla" → 1. Names with "sinus" are excluded.
   - "Inferior Alveolar Canal" or "mandibular canal" → 5. Left and right both map to 5.
   - Teeth named "upper"/"lower", or with an FDI value 11–28 / 31–48 → 3 / 4
   - Everything else maps to background: sinus, pharynx, bridge, crown, implant.
2. **ToothFairy (2023)**: `<case>/data.npy` with `<case>/gt_alpha.npy`, where canal = 1 → 5.
   These are NumPy arrays and must be converted before Slicer can load them.
3. **Anything else**: every volume file (`.nii(.gz)`, `.nrrd`, `.mha/.mhd`, `.gipl(.gz)`).
   - A file is treated as a label when its path has a separate word label/seg/mask/gt/annotation.
   - A label is paired with the image whose name matches once that word is removed.
   - An image with no matching label gets `"labels": null`.

Check `cases.json` the first time you use a new dataset.

## Datasets

| id | kind | access | licence | size | what it tests |
|---|---|---|---|---|---|
| `slicer-cbct-dental-surgery` | CBCT | direct (GitHub) | 3D Slicer sample data, no explicit licence | 57 MB | Loading a real dental CBCT (GIPL, 360×360×330 at 0.5 mm, pre/post-op). Segmentation smoke test. No labels. |
| `slicer-cbct-head` | CBCT | direct (GitHub) | Donated "to be used without any restrictions" | 157 MB | High-resolution head CBCT (NRRD, 667×667×433 at ~0.25 mm, rotated axes). Orientation and loader checks, smoke test. No labels. |
| `dentalsegmentator-model` | model | direct (Zenodo) | CC BY 4.0 | 230 MB | Pins the exact nnU-Net weights the planner runs. Not test data. |
| `toothfairy2` | CBCT | manual | CC BY-NC-SA 4.0 | ~40 GB | **Expert labels** for jaws, both inferior alveolar canals and FDI teeth. The closest open match to our 5 labels. |
| `toothfairy3` | CBCT | manual | CC BY-NC-SA 4.0 (check site) | large | Successor to ToothFairy2 (the site recommends it). Same use. |
| `toothfairy` | CBCT | manual | check site | ~15 GB | Mandibular canal only (dense labels), NumPy format. |
| `teeth3ds` | IOS | manual | CC BY-NC-ND 4.0 | ~4 GB | Intraoral scans (OBJ, upper/lower) with per-vertex FDI labels. Mesh loading and unit checks. |
| `dentex` | X-ray | direct (Zenodo) | CC BY 4.0 | 150 MB (11.1 GB with `--all-files`) | Panoramic X-rays (PNG) with enumeration and diagnosis boxes. 2D import and the "uncalibrated PNG" check. |
| `sts-tooth` | X-ray (+CBCT masks) | direct (Zenodo) | CC BY 4.0 | 31.8 GB | Panoramic X-rays at scale, plus CBCT tooth masks (teeth only). |
| `tufts-dental` | X-ray | manual | Registration, research use | ~1000 images | Panoramic X-rays with expert masks. |

### Notes per dataset

**DentalSegmentator training data is not public.** The paper
(medRxiv 10.1101/2024.03.18.24304458, J Dent 2024) trained on 470 CT/CBCT scans and tested
on 133 + 123. Its data availability statement releases only the model and the Slicer
extension. Zenodo record 10829675 holds the **model**: `Dataset112_DentalSegmentator_v100.zip`,
229.7 MB, md5 `b71cd5230168d28a4f71b078265b76be`. Its labels are 1 upper skull, 2 mandible,
3 upper teeth, 4 lower teeth and 5 mandibular canal, which match our values 1–5. Its
"upper skull" is wider than the maxilla. For expert-labelled CBCT, use ToothFairy2/3.

**ToothFairy2.**
- Format and labels: MHA in nnU-Net layout (`imagesTr`, `labelsTr`, `dataset.json`), with
  42 classes in an extended FDI scheme.
- Exact label values: the public page and the challenge PDF do **not** list them, so the
  script reads them from `dataset.json` rather than hard-coding them. It was tested on a
  mock `dataset.json` with these commonly reported names and values: 1 Lower Jawbone,
  2 Upper Jawbone, 3/4 Left/Right Inferior Alveolar Canal, 5/6 maxillary sinuses, 7 pharynx,
  8–10 bridge/crown/implant, 11–48 teeth (FDI). Check them against the real file.
- Citation: Bolelli F, et al. *Segmenting Maxillofacial Structures in CBCT Volumes*.
  CVPR 2025.

**ToothFairy (2023).** Cipriano M, et al. *Deep Segmentation of the Mandibular Canal: a New
3D Annotated Dataset of CBCT Volumes*. IEEE Access 2022;10:11500–11510.

**Teeth3DS+ / 3DTeethSeg22.**
- Data: OSF project `xctdy`, six parts to merge. Code and evaluation:
  <https://github.com/abenhamadou/3DTeethSeg22_challenge>.
- Licence: CC BY-NC-ND 4.0, stated in that repository's README.
- Citation: Ben-Hamadou A, et al. arXiv:2210.06094 (Teeth3DS+) and arXiv:2305.18277
  (3DTeethSeg'22).
- Kept manual because OSF anonymous download could not be checked from the build machine.

**DENTEX.**
- Record: Zenodo 7812323, which has `training_data.zip` (10.9 GB) and
  `validation_data.zip` (149.5 MB). By default only the validation set is downloaded.
- Citation: Hamamci IE, et al. arXiv:2305.19112 and arXiv:2303.06500. Data:
  doi:10.5281/zenodo.7812323.

**STS-Tooth.**
- Record: Zenodo 10597292, which has `SD-Tooth.zip.001` … `.015`. The script byte-joins
  the parts into `SD-Tooth.zip` before extracting.
- Unverified: whether these parts are a plain byte split. If extraction fails, join and
  extract them with 7-Zip instead.
- The page does not say which part holds which modality.

**Tufts Dental Database.** Panetta K, et al. IEEE JBHI 2022;26(4):1650–1659.
<https://tdd.ece.tufts.edu/>

**3D Slicer samples.** These come from the `SampleData` module in
<https://github.com/Slicer/Slicer>
(`Modules/Scripted/SampleData/SampleData.py`, entries `CBCTDentalSurgery` and
`CBCTMRHead`). Files are served from
`https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/<sha256>`.

## Verification status (checked 2026-12-04)

The build machine could reach only github.com and pypi.org. Zenodo, OSF, ditto and Tufts were
checked through web search and their public web pages, not by downloading.

| id | status |
|---|---|
| `slicer-cbct-dental-surgery` | **Downloaded and verified** with the script: SHA-256 matched, resume after truncation tested, `cases.json` and `MANIFEST.json` written. |
| `slicer-cbct-head` | **Downloaded and verified** with the script (SHA-256 matched). |
| `dentalsegmentator-model` | Record, file name, size and md5 confirmed from the Zenodo record page. The API call was not run here. |
| `dentex` | Record, files, sizes and md5 confirmed from the Zenodo record page. The API call was not run here. |
| `sts-tooth` | Record, files and md5 confirmed from the Zenodo record page. The split-zip join is untested. |
| `toothfairy2` | Access and licence from the ditto page. Layout from the ditto page (nnU-Net, MHA). Label values unverified. Indexing tested on a mock layout. |
| `toothfairy3`, `toothfairy` | URLs found by web search. Layouts not verified. |
| `teeth3ds` | OSF link and licence from the challenge GitHub README. Download not tested. |
| `tufts-dental` | Unverified: URL and access from memory and search results only. |

Checked and not included:
- GEPAR3D (Zenodo 15739014): files restricted, no-redistribution licence.
- A real intraoral STL hosted on GitHub: none found. MeshSegNet does not ship its scans, and
  the DCBIA-OrthoLab test-file releases could not be listed from here.

## CI use

Only the two Slicer samples come from GitHub, so they are the only ones a GitHub-only CI
runner can fetch:

```
python tools/fetch_datasets.py slicer-cbct-dental-surgery --dest data   # 57 MB, ~2 s here
```

They have **no expert labels**. Use them for loading and orientation checks and to confirm
segmentation runs. Use ToothFairy2/3 for accuracy (Dice) against expert labels.
