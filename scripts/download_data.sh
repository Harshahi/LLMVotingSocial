#!/usr/bin/env bash
# Optional: re-download the raw NYC and Alaska cast-vote records (about 650 MB) from Harvard
# Dataverse (Otis, doi:10.7910/DVN/AMK8PJ). Not needed to run the app or the analyses: the processed
# ballots are already in data/cvr/*.pkl. Delete a .pkl file to rebuild it from the raw download.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/cvr
for pair in 11593393:NYC_2021_DEM_Mayor 11845395:NYC_2025_DEM_Mayor 11593360:NYC_2021_DEM_Comptroller \
            11845413:NYC_2025_DEM_Comptroller 11593054:AK_2022_USHouse_Special 11593072:AK_2022_USSenate \
            11593062:AK_2022_Governor 11593169:AK_2024_USHouse; do
  id=${pair%%:*}; name=${pair#*:}
  echo "downloading $name"
  curl -sL -o "data/cvr/$name.tab" "https://dataverse.harvard.edu/api/access/datafile/$id"
done
