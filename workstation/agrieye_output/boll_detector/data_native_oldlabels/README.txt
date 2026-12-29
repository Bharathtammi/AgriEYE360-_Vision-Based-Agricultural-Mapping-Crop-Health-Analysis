
Build data_native_oldlabels (14 Dec 2026): the boll labels as they were BEFORE the 13 Dec cleaning, for run y11_oldlabels80.

  C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYEuild_oldlabels_set.py

The 13 Dec cleaning painted removed TRAIN bolls grey in the pictures. Here those grey patches are filled back in from the
1440 px copy of the same view (repo povs/ or pov_dataset/views/), enlarged to the full size. Only grey INSIDE a box the
cleaning removed is filled; older grey patches (hidden bolls from the November review) stay, as in y11's training data.
Views with no 1440 px copy (21 Jul views, 20 Aug diagonal views) keep their grey, and the old boxes on it are dropped.
Valid and test pictures were never greyed by the cleaning: copied as they are, with the old labels.
data_native itself is not changed.

train: 86 views had grey patches from the cleaning; 178 bolls filled back in, 59 left grey (labels dropped); train boxes kept 2734
